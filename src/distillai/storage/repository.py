import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

from distillai.config import AppConfig
from distillai.storage.sqlite_store import SQLiteStore
from distillai.storage.vector_store import ChromaVectorStore


class DistillRepository:
    """Facade for SQLite, Chroma, ranking, and topic extraction."""

    def __init__(
        self,
        config: AppConfig,
        *,
        sqlite_path: str | None = None,
        chroma_path: str | None = None,
    ):
        self.config = config
        self.sqlite = SQLiteStore(config, db_path=sqlite_path)
        self.sqlite.init_schema()
        self.vector = ChromaVectorStore(
            config,
            fetch_all_items_fn=self.sqlite.get_all_items,
            chroma_path=chroma_path,
        )
        self._alias_map: dict[str, str] = {}
        for canonical, aliases in config.topic_aliases.items():
            self._alias_map[canonical.lower()] = canonical
            for alias in aliases:
                self._alias_map[alias.lower()] = canonical

    @staticmethod
    def _parse_iso(dt_str: str | None) -> datetime:
        if not dt_str:
            return datetime.now(UTC)
        try:
            dt = datetime.fromisoformat(dt_str)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except Exception:
            return datetime.now(UTC)

    _ACRONYMS: ClassVar[dict[str, str]] = {
        "llm": "LLM",
        "llms": "LLMs",
        "moe": "MoE",
        "rag": "RAG",
        "vlm": "VLM",
        "vllm": "vLLM",
        "rl": "RL",
        "rlhf": "RLHF",
        "grpo": "GRPO",
        "gpu": "GPU",
        "cuda": "CUDA",
        "nlp": "NLP",
        "ocr": "OCR",
        "asr": "ASR",
        "tts": "TTS",
        "mcp": "MCP",
        "lora": "LoRA",
        "gguf": "GGUF",
        "api": "API",
        "mlops": "MLOps",
    }

    def normalize_tag(self, raw_tag: str) -> str:
        cleaned = raw_tag.strip(" \t\n\r\"'`#.,;:")
        cleaned = re.sub(r"[-_/]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) < 2:
            return ""
        low = cleaned.lower()
        if low in self.config.stop_tags:
            return ""
        if low in self._alias_map:
            return self._alias_map[low]
        words = [self._ACRONYMS.get(w.lower(), w.capitalize()) for w in cleaned.split()]
        return " ".join(words)

    def save_item(self, item: dict[str, Any]) -> None:
        self.sqlite.save_item(item)
        self.vector.upsert_item(item)

    def record_feedback(self, item_id: str, vote: int) -> tuple[bool, bool]:
        changed, should_refresh, payload = self.sqlite.record_vote(item_id, vote)
        if changed and payload:
            self.vector.upsert_feedback(item_id, payload)
        return changed, should_refresh

    def compute_ranked_feed(
        self,
        *,
        timeline: str = "Monthly",
        min_score: float = 6.0,
        platforms: list[str] | None = None,
        resource_types: list[str] | None = None,
        topic_filter: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cfg = settings or self.sqlite.get_user_settings()
        days = self.config.timeline_days.get(timeline, 30)
        now = datetime.now(UTC)
        cutoff = now - timedelta(days=days)

        boost_kws = [
            k.strip().lower()
            for k in cfg.get("boost_keywords", "").split(",")
            if k.strip()
        ]
        block_kws = [
            k.strip().lower()
            for k in cfg.get("block_keywords", "").split(",")
            if k.strip()
        ]

        w_vir = float(cfg.get("w_virality", 0.25))
        w_rec = float(cfg.get("w_recency", 0.25))
        w_res = float(cfg.get("w_research_depth", 0.30))
        w_com = float(cfg.get("w_community", 0.20))
        w_sum = max(1e-6, w_vir + w_rec + w_res + w_com)

        plat_set = set(platforms) if platforms else None
        type_set = set(resource_types) if resource_types else None

        ranked: list[dict[str, Any]] = []
        for item in self.sqlite.get_all_items(min_score=min_score):
            pub_dt = self._parse_iso(item.get("published_at") or item.get("created_at"))
            if timeline != "All" and pub_dt < cutoff:
                continue
            if plat_set and item.get("platform", "Other") not in plat_set:
                continue
            if type_set and item.get("resource_type", "News") not in type_set:
                continue

            haystack = (
                f"{item['title']} {item['summary']} {item['tags']} "
                f"{item['source_name']} {item.get('platform', '')}"
            ).lower()
            if any(bk in haystack for bk in block_kws):
                continue
            if topic_filter:
                tf = topic_filter.lower()
                norm_tags = {
                    self.normalize_tag(t).lower()
                    for t in (item.get("tags") or "").split(",")
                    if t.strip()
                }
                if tf not in norm_tags and tf not in haystack:
                    continue

            age_days = max(0.0, (now - pub_dt).total_seconds() / 86400.0)
            recency_score = 10.0 * math.exp(-age_days / max(1.0, min(days, 90) * 0.6))
            weighted = (
                w_vir * float(item.get("virality_score") or 5.0)
                + w_rec * recency_score
                + w_res
                * float(item.get("research_depth_score") or item["relevance_score"])
                + w_com * float(item.get("community_score") or 5.0)
            ) / w_sum

            boost_hits = sum(1 for kw in boost_kws if kw in haystack)
            kw_boost = min(2.0, boost_hits * 0.7)
            item["rank_score"] = min(
                10.0,
                round(
                    0.55 * float(item["relevance_score"]) + 0.45 * weighted + kw_boost,
                    1,
                ),
            )
            item["published_date"] = pub_dt.strftime("%Y-%m-%d")
            item["boost_hits"] = boost_hits
            ranked.append(item)

        ranked.sort(
            key=lambda x: (x["rank_score"], x.get("published_at") or ""), reverse=True
        )
        return ranked

    def _classify_topic(self, tag: str) -> str:
        tl = tag.lower()
        for cat, hints in self.config.category_hints.items():
            if any(h in tl for h in hints):
                return cat
        return "🔬 Research / Domain"

    def get_dynamic_topics(
        self,
        timeline: str = "Monthly",
        min_score: float = 6.0,
        settings: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        items = self.compute_ranked_feed(
            timeline=timeline, min_score=min_score, settings=settings
        )
        buckets: dict[str, dict[str, Any]] = {}
        for it in items:
            res_type = it.get("resource_type") or "News"
            seen = set()
            for raw_tag in (it.get("tags") or "").split(","):
                display = self.normalize_tag(raw_tag)
                if not display:
                    continue
                key = display.lower()
                if key in seen:
                    continue
                seen.add(key)
                if key not in buckets:
                    buckets[key] = {
                        "name": display,
                        "key": key,
                        "category": self._classify_topic(display),
                        "count": 0,
                        "top_score": 0.0,
                        "type_counts": {},
                    }
                buckets[key]["count"] += 1
                buckets[key]["top_score"] = max(
                    buckets[key]["top_score"], float(it.get("rank_score", 0.0))
                )
                tc = buckets[key]["type_counts"]
                tc[res_type] = tc.get(res_type, 0) + 1

        topics = list(buckets.values())
        topics.sort(key=lambda x: (x["count"], x["top_score"], x["name"]), reverse=True)
        return topics
