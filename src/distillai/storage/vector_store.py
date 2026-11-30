import contextlib
import math
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.client import SharedSystemClient

from distillai.config import AppConfig


class ChromaVectorStore:
    """Thread-safe ChromaDB cosine store with automatic HNSW/1032 self-healing."""

    def __init__(
        self,
        config: AppConfig,
        fetch_all_items_fn: Callable[[], list[dict[str, Any]]],
        *,
        chroma_path: str | None = None,
    ):
        self.config = config
        self.chroma_path = chroma_path or str(config.chroma_path)
        self._fetch_all_items = fetch_all_items_fn
        self._lock = threading.Lock()
        self._client: Any = None

    def _get_collections(self) -> tuple[Any, Any]:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.chroma_path)
        items_col = self._client.get_or_create_collection(
            name="distilled_items", metadata={"hnsw:space": "cosine"}
        )
        prefs_col = self._client.get_or_create_collection(
            name="feedback_memory", metadata={"hnsw:space": "cosine"}
        )
        return items_col, prefs_col

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                with contextlib.suppress(Exception):
                    self._client._system.stop()
                self._client = None

    def _hard_reset(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client._system.stop()
        SharedSystemClient.clear_system_cache()
        self._client = None
        if Path(self.chroma_path).exists():
            shutil.rmtree(self.chroma_path, ignore_errors=True)
        self._client = chromadb.PersistentClient(path=self.chroma_path)

    def rebuild_from_sqlite(self) -> None:
        rows = self._fetch_all_items()
        with self._lock:
            if self._client is None:
                self._client = chromadb.PersistentClient(path=self.chroma_path)
            try:
                for name in ("distilled_items", "feedback_memory"):
                    with contextlib.suppress(Exception):
                        self._client.delete_collection(name)
                items_col, prefs_col = self._get_collections()
            except Exception:
                self._hard_reset()
                items_col, prefs_col = self._get_collections()

            if not rows:
                return

            item_ids, item_docs, item_metas = [], [], []
            fb_ids, fb_docs, fb_metas = [], [], []
            for r in rows:
                item_ids.append(r["id"])
                item_docs.append(
                    f"{r['title']} ({r['resource_type']})\n"
                    f"{r['summary']}\n{r['why_it_matters']}"
                )
                item_metas.append(
                    {
                        "source": r["source_name"],
                        "url": r["url"],
                        "score": float(r["relevance_score"] or 0.0),
                    }
                )
                if r["feedback"] and int(r["feedback"]) != 0:
                    label = "LIKED" if int(r["feedback"]) > 0 else "DISLIKED"
                    fb_ids.append(f"fb_{r['id']}")
                    fb_docs.append(f"[{label}] {r['title']}: {r['summary']}")
                    fb_metas.append(
                        {
                            "vote": int(r["feedback"]),
                            "source": r["source_name"],
                            "timestamp": float(r["feedback_at"] or time.time()),
                        }
                    )

            items_col.upsert(ids=item_ids, documents=item_docs, metadatas=item_metas)
            if fb_ids:
                prefs_col.upsert(ids=fb_ids, documents=fb_docs, metadatas=fb_metas)

    def _run_with_heal(self, fn: Callable[[Any, Any], Any]) -> Any:
        for attempt in range(2):
            try:
                with self._lock:
                    items_col, prefs_col = self._get_collections()
                    return fn(items_col, prefs_col)
            except Exception as e:
                err = str(e).lower()
                if attempt == 0 and any(
                    k in err
                    for k in (
                        "hnsw",
                        "nothing found on disk",
                        "1032",
                        "readonly",
                        "empty_chroma_check",
                    )
                ):
                    print(
                        "[ChromaDB] Self-healing vector store from SQLite "
                        f"({err[:60]})...",
                        flush=True,
                    )
                    self.rebuild_from_sqlite()
                    continue
                raise
        return None

    def upsert_item(self, item: dict[str, Any]) -> None:
        self._run_with_heal(
            lambda items_col, _: items_col.upsert(
                ids=[item["id"]],
                documents=[
                    (
                        f"{item['title']} ({item.get('resource_type', 'News')})\n"
                        f"{item['summary']}\n{item['why_it_matters']}"
                    )
                ],
                metadatas=[
                    {
                        "source": item["source_name"],
                        "url": item["url"],
                        "score": float(item["relevance_score"]),
                    }
                ],
            )
        )

    def upsert_feedback(self, item_id: str, payload: dict[str, Any]) -> None:
        label = "LIKED" if payload["vote"] > 0 else "DISLIKED"
        self._run_with_heal(
            lambda _, prefs_col: prefs_col.upsert(
                ids=[f"fb_{item_id}"],
                documents=[f"[{label}] {payload['title']}: {payload['summary']}"],
                metadatas=[
                    {
                        "vote": int(payload["vote"]),
                        "source": payload["source_name"],
                        "timestamp": float(payload["timestamp"]),
                    }
                ],
            )
        )

    def title_min_distance(self, title: str) -> float:
        def _query(items_col: Any, _: Any) -> float:
            if items_col.count() == 0:
                return 1.0
            res = items_col.query(query_texts=[title], n_results=1)
            dists = res.get("distances")
            if dists and dists[0]:
                return float(dists[0][0])
            return 1.0

        return float(self._run_with_heal(_query))

    def is_duplicate(self, title: str, threshold: float) -> bool:
        return self.title_min_distance(title) < threshold

    def query_items_with_ids(
        self,
        question: str,
        n_results: int = 5,
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        def _query(items_col: Any, _: Any) -> list[dict[str, Any]]:
            cnt = items_col.count()
            if cnt == 0:
                raise RuntimeError("empty_chroma_check")
            res = items_col.query(
                query_texts=[question],
                n_results=min(n_results, cnt),
                include=["documents", "distances", "metadatas"],
            )
            ids = res["ids"][0] if res.get("ids") else []
            docs = res["documents"][0] if res.get("documents") else []
            dists = res["distances"][0] if res.get("distances") else []
            metas = res["metadatas"][0] if res.get("metadatas") else []
            hits: list[dict[str, Any]] = []
            for doc_id, doc, dist, meta in zip(ids, docs, dists, metas, strict=False):
                d_val = float(dist)
                if max_distance is not None and d_val > max_distance:
                    continue
                hits.append(
                    {
                        "id": str(doc_id),
                        "document": str(doc),
                        "distance": round(d_val, 4),
                        "metadata": meta or {},
                    }
                )
            return hits

        return self._run_with_heal(_query) or []

    def query_items(
        self, question: str, n_results: int = 5, max_distance: float = 0.72
    ) -> list[str]:
        hits = self.query_items_with_ids(
            question, n_results=n_results, max_distance=max_distance
        )
        return [h["document"] for h in hits]

    def get_recent_feedback_context(self, query_text: str, n_results: int = 3) -> str:
        def _query(_: Any, prefs_col: Any) -> Any:
            cnt = prefs_col.count()
            if cnt == 0:
                return None
            return prefs_col.query(
                query_texts=[query_text],
                n_results=min(6, cnt),
                include=["documents", "distances", "metadatas"],
            )

        res = self._run_with_heal(_query)
        if not res or not res.get("documents") or not res["documents"][0]:
            return "None yet."

        now = time.time()
        ranked = []
        for doc, dist, meta in zip(
            res["documents"][0],
            res["distances"][0],
            res["metadatas"][0],
            strict=False,
        ):
            ts = float((meta or {}).get("timestamp", now))
            age_days = max(0.0, (now - ts) / 86400.0)
            recency_w = math.exp(-age_days / 30.0)
            sim = max(0.0, 1.0 - float(dist))
            ranked.append((sim * (0.6 + 0.4 * recency_w), age_days, doc))

        ranked.sort(key=lambda x: x[0], reverse=True)
        return "\n".join(
            f"- ({int(age)}d ago) {doc}" for _, age, doc in ranked[:n_results]
        )

    def compute_centroid_boost(self, text: str) -> float:
        max_boost = float(self.config.agent["centroid_max_boost"])

        def _fetch(_: Any, prefs_col: Any) -> tuple[Any, Any]:
            if prefs_col.count() < 2 or prefs_col._embedding_function is None:
                return None, None
            data = prefs_col.get(include=["embeddings", "metadatas"])
            item_vec = [float(v) for v in prefs_col._embedding_function([text])[0]]
            return data, item_vec

        data, item_vec = self._run_with_heal(_fetch)
        if not data or item_vec is None:
            return 0.0

        embeddings = data.get("embeddings")
        metadatas = data.get("metadatas") or []
        if embeddings is None or len(embeddings) == 0:
            return 0.0

        now = time.time()
        dim = len(item_vec)
        like_sum, like_w = [0.0] * dim, 0.0
        dislike_sum, dislike_w = [0.0] * dim, 0.0

        for emb, meta in zip(embeddings, metadatas, strict=False):
            vote = int((meta or {}).get("vote", 0))
            ts = float((meta or {}).get("timestamp", now))
            w = math.exp(-max(0.0, (now - ts) / 86400.0) / 30.0)
            if vote > 0:
                for i in range(dim):
                    like_sum[i] += float(emb[i]) * w
                like_w += w
            elif vote < 0:
                for i in range(dim):
                    dislike_sum[i] += float(emb[i]) * w
                dislike_w += w

        if like_w == 0 and dislike_w == 0:
            return 0.0

        user_vec = [0.0] * dim
        if like_w > 0:
            for i in range(dim):
                user_vec[i] += like_sum[i] / like_w
        if dislike_w > 0:
            for i in range(dim):
                user_vec[i] -= 0.5 * (dislike_sum[i] / dislike_w)

        dot = sum(x * y for x, y in zip(item_vec, user_vec, strict=True))
        na = math.sqrt(sum(x * x for x in item_vec))
        nb = math.sqrt(sum(y * y for y in user_vec))
        sim = float(dot) / (na * nb) if na > 0 and nb > 0 else 0.0
        return float(round(max(-max_boost, min(max_boost, sim * max_boost * 1.5)), 2))
