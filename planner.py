import os
import re
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict

from utils.groq_client import groq_client
from config import config


@dataclass
class SearchPlan:
    """Structured output of the planner — easy to use downstream"""
    original_query: str
    main_intent: str
    query_type: str                    # factual / comparison / survey / method / emerging / controversial / other
    sub_questions: List[str] = field(default_factory=list)
    core_keywords: List[str] = field(default_factory=list)
    named_entities: List[str] = field(default_factory=list)   # models, people, datasets, methods, ...
    search_phases: List[Dict[str, Any]] = field(default_factory=list)  # allows multi-step search
    recommended_search_types: List[str] = field(default_factory=list)  # web, arxiv, semantic-scholar, patents, x-posts, clinical-trials, ...
    target_paper_count: int = 8
    needs_iteration: bool = False
    time_scope: Optional[str] = None          # "last 2 years", "2015–2023", "classic papers", null
    domain_hints: List[str] = field(default_factory=list)   # llm, cv, robotics, quantum-chemistry, ...
    estimated_difficulty: str = "medium"      # easy / medium / hard / very-hard
    reasoning_steps: List[str] = field(default_factory=list)
    tokens_used: int = 0
    latency: float = 0.0


class PlannerAgent:
    """Improved query understanding & decomposition agent"""

    def __init__(self):
        self.prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "prompts", "planner_v2_prompt.txt"
        )
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def plan(self, query: str, user_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Returns dict version of SearchPlan (serializable)
        """
        prompt = self.prompt_template.format(
            query=query.strip(),
            user_context=user_context or "No additional user context provided."
        )

        raw_result = groq_client.complete_json(
            prompt=prompt,
            model=config.FAST_MODEL,          # mistral-small-24b, llama-3.1-70b, gemma2-27b, etc.
            temperature=0.15,
            max_tokens=1400,
            response_format={"type": "json_object"}
        )

        parsed = raw_result.get("parsed")

        if not parsed or not isinstance(parsed, dict):
            return self._fallback_plan(query, raw_result)

        # Map to structured dataclass + add safety defaults
        plan = self._parse_to_structured_plan(parsed, query)

        # Lightweight keyword fallback / enrichment
        if len(plan.core_keywords) <= 2:
            plan.core_keywords = self._extract_keywords(query, min_length=3, top_k=6)

        return asdict(plan)

    def _parse_to_structured_plan(self, raw: Dict, original_query: str) -> SearchPlan:
        p = SearchPlan(
            original_query=original_query,
            main_intent=raw.get("main_intent", original_query[:120]),
            query_type=raw.get("query_type", "other"),
            sub_questions=raw.get("sub_questions", []) or [original_query],
            core_keywords=raw.get("core_keywords", []),
            named_entities=raw.get("named_entities", []),
            search_phases=raw.get("search_phases", []),
            recommended_search_types=raw.get("recommended_search_types", ["academic", "web"]),
            target_paper_count=int(raw.get("target_paper_count", config.DEFAULT_PAPERS_K)),
            needs_iteration=bool(raw.get("needs_iteration", False)),
            time_scope=raw.get("time_scope"),
            domain_hints=raw.get("domain_hints", []),
            estimated_difficulty=raw.get("estimated_difficulty", "medium"),
            reasoning_steps=raw.get("reasoning_steps", []),
            tokens_used=raw.get("tokens_used", 0),
            latency=raw.get("latency", 0.0),
        )

        # Minimal post-processing / cleanup
        p.search_phases = p.search_phases[:4]  # prevent runaway plans
        p.sub_questions = [q.strip() for q in p.sub_questions if q.strip()][:6]
        p.core_keywords = [k.lower().strip() for k in p.core_keywords if len(k.strip()) >= 3][:10]

        return p

    def _fallback_plan(self, query: str, raw_result: Dict) -> Dict[str, Any]:
        return asdict(SearchPlan(
            original_query=query,
            main_intent=query,
            query_type="other",
            sub_questions=[query],
            core_keywords=self._extract_keywords(query),
            recommended_search_types=["web", "academic"],
            target_paper_count=config.DEFAULT_PAPERS_K,
            needs_iteration=False,
            reasoning_steps=["Fallback plan — LLM output could not be parsed"],
            tokens_used=raw_result.get("tokens_used", 0),
            latency=raw_result.get("latency", 0.0),
        ))

    def _extract_keywords(self, text: str, min_length: int = 3, top_k: int = 6) -> List[str]:
        """Very simple but reliable fallback keyword extractor"""
        STOP = {
            "what", "how", "why", "when", "where", "which", "who", "whom",
            "is", "are", "was", "were", "be", "been", "being", "have", "has",
            "had", "do", "does", "did", "can", "could", "should", "would",
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "into", "about", "between",
            "through", "during", "before", "after", "above", "below", "up", "down"
        }

        words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9-]{2,}\b', text.lower())
        candidates = [w for w in words if w not in STOP and len(w) >= min_length]

        from collections import Counter
        return [w for w, _ in Counter(candidates).most_common(top_k)]