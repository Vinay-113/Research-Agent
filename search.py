"""
Search Agent — arXiv paper retrieval with better safety & flexibility
"""
import time
import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, asdict

import arxiv

from config import config

logger = logging.getLogger(__name__)


@dataclass
class PaperMetadata:
    """Structured metadata of an arXiv paper."""

    paper_id: str
    title: str
    authors: List[str]
    abstract: str
    published_year: str
    pdf_url: str
    arxiv_url: str
    categories: List[str]
    published_date_iso: Optional[str] = None  # ISO format if needed downstream

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SearchAgent:
    """
    Improved arXiv search client with rate limiting awareness,
    pagination support, better query construction and error handling.
    """

    def __init__(
        self,
        page_size: int = 200,
        delay_seconds: float = 3.1,           # arXiv recommendation: ≥ 3s
        num_retries: int = 4,
        max_results_hard_limit: int = 800,    # practical limit to avoid abuse
    ):
        self.client = arxiv.Client(
            page_size=page_size,
            delay_seconds=delay_seconds,
            num_retries=num_retries,
        )
        self.max_results_hard_limit = max_results_hard_limit

    def search(
        self,
        keywords: List[str],
        categories: Optional[List[str]] = None,      # e.g. ["cs.AI", "cs.LG", "stat.ML"]
        start_date: Optional[str] = None,            # YYYY-MM-DD
        end_date: Optional[str] = None,              # YYYY-MM-DD
        max_results: Optional[int] = None,
        sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
        sort_order: arxiv.SortOrder = arxiv.SortOrder.Descending,
    ) -> List[PaperMetadata]:
        """
        Search arXiv with improved query building and filtering.

        Returns up to max_results (or hard limit), sorted as requested.
        """
        max_results = min(max_results or config.DEFAULT_PAPERS_K, self.max_results_hard_limit)

        query_parts = []

        # Keywords — search in title + abstract
        if keywords:
            safe_keywords = [self._sanitize_term(kw) for kw in keywords if kw.strip()]
            if safe_keywords:
                # Use ti: and abs: fields → better precision
                term_clauses = []
                for term in safe_keywords[:5]:  # avoid query explosion
                    if " " in term:
                        term_clauses.append(f'ti:"{term}" OR abs:"{term}"')
                    else:
                        term_clauses.append(f'ti:{term} OR abs:{term}')
                query_parts.append(" OR ".join(term_clauses))

        # Category filter (au:cat)
        if categories:
            cat_clauses = [f"cat:{cat}" for cat in categories if cat.strip()]
            if cat_clauses:
                query_parts.append(" OR ".join(cat_clauses))

        # Date range
        date_query = self._build_date_query(start_date, end_date)
        if date_query:
            query_parts.append(date_query)

        if not query_parts:
            logger.warning("Empty query → fallback to broad search")
            query = "all:machine learning"
        else:
            query = " AND ".join(f"({p})" for p in query_parts if p)

        logger.info(f"arXiv query: {query} | max={max_results} | sort={sort_by.name}")

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sort_by,
            sort_order=sort_order,
        )

        papers = []
        try:
            for result in self.client.results(search):
                papers.append(self._parse_result(result))
        except arxiv.UnexpectedEmptyPageError:
            logger.warning("arXiv returned empty page — possibly transient. Stopping.")
        except Exception as e:
            logger.exception(f"arXiv search failed: {e}")

        return papers

    def search_by_id(self, paper_ids: List[str]) -> List[PaperMetadata]:
        """Fetch papers by exact arXiv IDs (e.g. ['2312.07034', '2401.12345v2'])."""
        if not paper_ids:
            return []

        clean_ids = [pid.strip().split("v")[0] for pid in paper_ids if pid.strip()]  # remove version

        papers = []
        try:
            search = arxiv.Search(id_list=clean_ids[:200])  # API limit per call
            for result in self.client.results(search):
                papers.append(self._parse_result(result))
        except Exception as e:
            logger.exception(f"Fetch by ID failed: {e}")

        return papers

    def _parse_result(self, result: arxiv.Result) -> PaperMetadata:
        paper_id = result.get_short_id()  # nicer than splitting entry_id

        return PaperMetadata(
            paper_id=paper_id,
            title=result.title.strip(),
            authors=[a.name.strip() for a in result.authors],
            abstract=result.summary.strip(),
            published_year=str(result.published.year) if result.published else "n/a",
            pdf_url=result.pdf_url,
            arxiv_url=result.entry_id,
            categories=[c.strip() for c in result.categories],
            published_date_iso=result.published.isoformat() if result.published else None,
        )

    @staticmethod
    def _sanitize_term(term: str) -> str:
        """Remove dangerous characters, keep meaningful ones."""
        term = term.strip().replace('"', '').replace("'", "")
        term = "".join(c for c in term if c.isalnum() or c in " -:_.")
        return term.strip()

    @staticmethod
    def _build_date_query(start: Optional[str], end: Optional[str]) -> Optional[str]:
        if not start and not end:
            return None

        parts = []
        if start:
            # arXiv likes YYYYMMDD
            start_clean = start.replace("-", "")[:8]
            parts.append(f"submittedDate: [{start_clean} TO ")
        if end:
            end_clean = end.replace("-", "")[:8]
            if parts:
                parts[-1] = parts[-1][:-4] + f"{end_clean}]"
            else:
                parts.append(f"submittedDate: [* TO {end_clean}]")
        else:
            parts[-1] += "*]"

        return parts[0] if parts else None

    def get_papers_metadata(self, papers: List[PaperMetadata]) -> List[Dict[str, Any]]:
        return [p.to_dict() for p in papers]


# Quick usage example (for testing)
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    agent = SearchAgent(delay_seconds=3.2)

    results = agent.search(
        keywords=["test-time compute", "test-time scaling"],
        categories=["cs.LG", "cs.AI"],
        max_results=12,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    print(f"Found {len(results)} papers")
    for p in results[:3]:
        print(f"• {p.title[:70]}…  ({p.paper_id})  {p.published_year}")