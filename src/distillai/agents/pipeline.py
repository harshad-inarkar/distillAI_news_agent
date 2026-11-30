from typing import Any, ClassVar

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from distillai.llm.factory import LLMFactory
from distillai.models import (
    DistilledSignal,
    EvalCheck,
    ItemState,
    PersonaProfile,
    RelevanceGrade,
)
from distillai.storage.repository import DistillRepository


class DistillPipeline:
    """LangGraph pipeline for ingestion, grading, distillation, and synthesis."""

    DEPTH_MAP: ClassVar[dict[int, str]] = {
        1: "Executive brief: 2 ultra-short bullets, zero jargon.",
        2: "Product-focused: 2-3 clear bullets highlighting capabilities.",
        3: "Balanced AI engineer brief: 3 crisp bullets with key specs.",
        4: (
            "Deep technical brief: include architecture, training/inference "
            "details, benchmarks if present."
        ),
        5: (
            "Research-grade brief: methodology, exact numbers, limitations, "
            "and engineering trade-offs."
        ),
    }

    def __init__(self, repo: DistillRepository, llm_factory: LLMFactory):
        self.repo = repo
        self.llm = llm_factory
        self.graph = self._build_graph()

    def deduplicate_node(self, state: ItemState) -> ItemState:
        threshold = state["settings"].get("dedup_threshold", 0.22)
        return {
            **state,
            "is_duplicate": self.repo.vector.is_duplicate(state["title"], threshold),
        }

    def grade_relevance_node(self, state: ItemState) -> ItemState:
        cfg = state["settings"]
        fast_llm = self.llm.get_llm(
            tier="fast",
            provider=cfg.get("provider"),
            max_tokens=350,
            enable_thinking=False,
        )

        persona_rules = (
            self.repo.sqlite.get_persona_rules() or "No consolidated persona yet."
        )
        feedback_ctx = self.repo.vector.get_recent_feedback_context(
            state["title"], n_results=3
        )
        centroid_boost = self.repo.vector.compute_centroid_boost(
            f"{state['title']} {state['raw_content'][:300]}"
        )

        topic_instruction = (
            (
                "NO TOPIC FILTER: Score purely on technical signal, novelty, "
                "and real-world impact across all of AI."
            )
            if cfg.get("no_filter", True)
            else (
                "Prioritize these topics: "
                f"{cfg.get('topics_prompt', 'General AI Engineering')}"
            )
        )
        boost_note = (
            f"\nBoost keywords (reward if relevant): {cfg.get('boost_keywords', '')}"
            if cfg.get("boost_keywords")
            else ""
        )
        block_note = (
            f"\nBlock keywords (score 0 if matched): {cfg.get('block_keywords', '')}"
            if cfg.get("block_keywords")
            else ""
        )

        prompt = (
            "You are a fast System-1 AI signal filter. "
            "Score this update from 0 to 10, and separately score its "
            "research_depth from 0 to 10.\n"
            f"{topic_instruction}{boost_note}{block_note}\n"
            "Novelty vs Popularity Bias (0=viral community buzz, "
            "1=brand-new technical novelty): "
            f"{cfg.get('novelty_bias', 0.65)}\n\n"
            "User Semantic Persona Profile:\n"
            f"{persona_rules}\n\n"
            "Recent Similar Feedback:\n"
            f"{feedback_ctx}\n\n"
            f"Title: {state['title']}\n"
            "Platform / Source: "
            f"{state.get('platform', 'Other')} / {state['source_name']} "
            f"({state.get('resource_type', 'News')})\n"
            f"Content: {state['raw_content']}\n\n"
            "Penalize PR fluff, vague hype, listicles, and clickbait. "
            "Reward concrete releases, benchmarks, open weights, code, and papers."
        )

        grade = self.llm.invoke_structured(fast_llm, RelevanceGrade, prompt)
        trust_w = cfg.get("trust_weight", 0.3)
        blended = (
            grade.score * (1.0 - trust_w)
            + (grade.score * state.get("trust_score", 0.8)) * trust_w
        )
        final_score = float(max(0.0, min(10.0, blended + centroid_boost)))
        return {
            **state,
            "relevance_score": round(final_score, 1),
            "research_depth_score": round(float(grade.research_depth), 1),
        }

    def distill_node(self, state: ItemState) -> ItemState:
        cfg = state["settings"]
        smart_llm = self.llm.get_llm(
            tier="smart",
            provider=cfg.get("provider"),
            max_tokens=900,
            enable_thinking=False,
        )
        depth = cfg.get("technical_depth", 3)
        persona_rules = self.repo.sqlite.get_persona_rules()
        persona_note = (
            f"\nUser focus preferences:\n{persona_rules}" if persona_rules else ""
        )
        fix_note = (
            f"\nFix this critique from your previous draft: {state['eval_critique']}"
            if state.get("eval_critique")
            else ""
        )

        preferred_topics = ", ".join(self.repo.config.topic_aliases.keys())
        prompt = (
            "Distill this AI update.\n"
            f"Style requirement: {self.DEPTH_MAP.get(depth, self.DEPTH_MAP[3])}\n"
            "STRICT RULE: Only state facts explicitly present in the source. "
            "Never invent metrics, architecture details, or model sizes.\n"
            "TAG RULES: Return 2 to 3 broad, clean Title Case topic tags "
            "(no quotes, no hashtags, no hyphens). Prefer these standard "
            f"topics whenever applicable: {preferred_topics}. "
            "Avoid narrow implementation words (e.g., offloading, vulkan) "
            "when a broader topic fits."
            f"{persona_note}{fix_note}\n\n"
            f"Title: {state['title']}\n"
            f"Content: {state['raw_content']}"
        )

        res = self.llm.invoke_structured(smart_llm, DistilledSignal, prompt)
        return {
            **state,
            "summary": res.summary,
            "why_it_matters": res.why_it_matters,
            "tags": res.tags,
            "eval_passed": True,
            "retries": state.get("retries", 0) + 1,
        }

    def self_eval_node(self, state: ItemState) -> ItemState:
        cfg = state["settings"]
        judge_llm = self.llm.get_llm(
            tier="fast",
            provider=cfg.get("provider"),
            max_tokens=300,
            enable_thinking=False,
        )
        prompt = (
            "Check faithfulness and conciseness.\n"
            f"Source: {state['title']} — {state['raw_content']}\n"
            f"Summary: {state['summary']}\n"
            f"Why it matters: {state['why_it_matters']}\n"
            "Fail if any number, claim, or entity is hallucinated beyond "
            "the source, or if verbose."
        )
        res = self.llm.invoke_structured(judge_llm, EvalCheck, prompt)
        return {**state, "eval_passed": res.passed, "eval_critique": res.critique}

    def persist_node(self, state: ItemState) -> ItemState:
        self.repo.save_item(dict(state))
        return state

    @staticmethod
    def _route_after_dedup(state: ItemState) -> str:
        return END if state["is_duplicate"] else "grade_relevance"

    @staticmethod
    def _route_after_grade(state: ItemState) -> str:
        return (
            "distill"
            if state["relevance_score"] >= state["settings"].get("min_score", 6.5)
            else END
        )

    @staticmethod
    def _route_after_distill(state: ItemState) -> str:
        return (
            "persist" if state["settings"].get("skip_self_eval", True) else "self_eval"
        )

    @staticmethod
    def _route_after_eval(state: ItemState) -> str:
        return (
            "persist" if (state["eval_passed"] or state["retries"] >= 2) else "distill"
        )

    def _build_graph(self) -> CompiledStateGraph:
        builder = StateGraph(ItemState)
        builder.add_node("deduplicate", self.deduplicate_node)
        builder.add_node("grade_relevance", self.grade_relevance_node)
        builder.add_node("distill", self.distill_node)
        builder.add_node("self_eval", self.self_eval_node)
        builder.add_node("persist", self.persist_node)

        builder.add_edge(START, "deduplicate")
        builder.add_conditional_edges(
            "deduplicate",
            self._route_after_dedup,
            {END: END, "grade_relevance": "grade_relevance"},
        )
        builder.add_conditional_edges(
            "grade_relevance", self._route_after_grade, {END: END, "distill": "distill"}
        )
        builder.add_conditional_edges(
            "distill",
            self._route_after_distill,
            {"persist": "persist", "self_eval": "self_eval"},
        )
        builder.add_conditional_edges(
            "self_eval",
            self._route_after_eval,
            {"persist": "persist", "distill": "distill"},
        )
        builder.add_edge("persist", END)
        return builder.compile()

    def run_batch(
        self, chunk: list[dict[str, Any]], max_concurrency: int = 6
    ) -> list[Any]:
        return self.graph.batch(
            chunk, config={"max_concurrency": max_concurrency}, return_exceptions=True
        )

    def refresh_persona_profile(self, provider: str | None = None) -> str:
        recent = self.repo.sqlite.get_recent_feedback_items(limit=20)
        if len(recent) < 2:
            return self.repo.sqlite.get_persona_rules()

        lines = [
            (
                f"[{'LIKED' if r['feedback'] > 0 else 'DISLIKED'}] "
                f"({r['source_name']} / {r['category']}) {r['title']} — "
                f"{r['summary'][:180]}"
            )
            for r in recent
        ]
        smart_llm = self.llm.get_llm(
            tier="smart",
            provider=provider,
            temperature=0.2,
            max_tokens=400,
            enable_thinking=False,
        )
        prompt = (
            "Analyze this user's recent AI news feedback and synthesize up to 5 "
            "crisp, actionable filtering rules.\n"
            "Focus on concrete patterns (preferred topics, technical depth, "
            "model types, and noise patterns to reject).\n\n"
            f"Recent Feedback:\n{chr(10).join(lines)}"
        )
        res = self.llm.invoke_structured(smart_llm, PersonaProfile, prompt)
        formatted = "\n".join(f"- {rule}" for rule in res.rules)
        self.repo.sqlite.save_persona_rules(formatted)
        return formatted
