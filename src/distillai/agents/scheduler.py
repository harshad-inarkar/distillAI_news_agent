import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

from distillai.agents.pipeline import DistillPipeline
from distillai.ingestion.fetcher import FeedIngestor
from distillai.storage.repository import DistillRepository


class SyncScheduler:
    """Thread-safe sync executor with an in-process background schedule loop."""

    INTERVALS_HOURS: ClassVar[dict[str, float]] = {
        "Off": 0.0,
        "Daily": 24.0,
        "Weekly": 168.0,
        "Monthly": 720.0,
    }

    def __init__(
        self,
        repo: DistillRepository,
        ingestor: FeedIngestor,
        pipeline: DistillPipeline,
    ):
        self.repo = repo
        self.ingestor = ingestor
        self.pipeline = pipeline
        self._sync_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_summary: str = ""

    @property
    def is_running(self) -> bool:
        return self._sync_lock.locked()

    @staticmethod
    def build_runtime_settings(cfg: dict[str, Any]) -> dict[str, Any]:
        no_filter = cfg["filter_mode"] == "No Filters (All AI Signal)"
        if cfg["filter_mode"] == "Curated Topics":
            topics_prompt = ", ".join(cfg.get("curated_topics", [])) or "General AI"
        elif cfg["filter_mode"] == "Open-Ended Prompt":
            topics_prompt = cfg.get("open_ended_prompt", "")
        else:
            topics_prompt = ""
        return {
            "provider": cfg["provider"],
            "no_filter": no_filter,
            "topics_prompt": topics_prompt,
            "boost_keywords": cfg.get("boost_keywords", ""),
            "block_keywords": cfg.get("block_keywords", ""),
            "min_score": cfg["min_score"],
            "technical_depth": cfg["technical_depth"],
            "novelty_bias": cfg.get("novelty_bias", 0.65),
            "trust_weight": cfg["trust_weight"],
            "dedup_threshold": cfg["dedup_threshold"],
            "skip_self_eval": cfg["skip_self_eval"],
        }

    def run_sync(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        if not self._sync_lock.acquire(blocking=False):
            return {"skipped": True, "reason": "Sync already in progress."}

        try:
            active_cfg = cfg or self.repo.sqlite.get_user_settings()
            provider = str(active_cfg["provider"])
            t0 = time.time()

            if on_progress:
                on_progress("Fetching active platforms in parallel...", 0.05)

            raw_items, report = self.ingestor.fetch_all(
                max_per_source=int(active_cfg["max_per_source"]),
                block_keywords=str(active_cfg.get("block_keywords", "")),
            )

            runtime_settings = self.build_runtime_settings(active_cfg)
            inputs = [
                {
                    **raw,
                    "settings": runtime_settings,
                    "is_duplicate": False,
                    "relevance_score": 0.0,
                    "summary": "",
                    "why_it_matters": "",
                    "tags": [],
                    "eval_passed": False,
                    "eval_critique": "",
                    "retries": 0,
                }
                for raw in raw_items
            ]

            concurrency = (
                1
                if provider == "openrouter"
                else int(self.repo.config.agent["batch_concurrency"])
            )
            kept = failed = done = 0
            total = max(1, len(inputs))

            for i in range(0, len(inputs), concurrency):
                chunk = inputs[i : i + concurrency]
                if on_progress:
                    end_idx = min(i + concurrency, len(inputs))
                    on_progress(
                        f"Processing {i + 1}-{end_idx} / {len(inputs)}...",
                        done / total,
                    )
                results = self.pipeline.run_batch(chunk, max_concurrency=concurrency)
                for out in results:
                    if isinstance(out, Exception):
                        failed += 1
                        print(f"[Sync Error] {out}", flush=True)
                    elif (
                        isinstance(out, dict)
                        and not out["is_duplicate"]
                        and out["relevance_score"] >= active_cfg["min_score"]
                    ):
                        kept += 1
                done += len(chunk)
                if on_progress:
                    on_progress(f"Processed {done} / {len(inputs)}...", done / total)
                if provider == "openrouter":
                    time.sleep(3.1)

            self.repo.sqlite.set_last_sync_at()
            elapsed = round(time.time() - t0, 1)
            self.last_summary = (
                f"Scanned {len(raw_items)} in {elapsed}s -> Kept {kept}"
                + (f" · Failed {failed}" if failed else "")
            )
            return {
                "skipped": False,
                "scanned": len(raw_items),
                "kept": kept,
                "failed": failed,
                "elapsed": elapsed,
                "report": report,
            }
        finally:
            self._sync_lock.release()

    def get_next_run_text(self, frequency: str) -> str:
        hours = self.INTERVALS_HOURS.get(frequency, 0.0)
        if hours <= 0:
            return "Disabled"
        last_iso = self.repo.sqlite.get_last_sync_at()
        if not last_iso:
            return "Due immediately (not synced yet)"
        try:
            last_dt = datetime.fromisoformat(last_iso)
            if not last_dt.tzinfo:
                last_dt = last_dt.replace(tzinfo=UTC)
            next_dt = (last_dt + timedelta(hours=hours)).astimezone()
            if next_dt <= datetime.now().astimezone():
                return "Due now (queued on next check)"
            return next_dt.strftime("%b %d, %Y · %I:%M %p")
        except Exception:
            return "Pending"

    def _is_due(self, frequency: str) -> bool:
        hours = self.INTERVALS_HOURS.get(frequency, 0.0)
        if hours <= 0:
            return False
        last_iso = self.repo.sqlite.get_last_sync_at()
        if not last_iso:
            return True
        try:
            last_dt = datetime.fromisoformat(last_iso)
            if not last_dt.tzinfo:
                last_dt = last_dt.replace(tzinfo=UTC)
            return datetime.now(UTC) >= last_dt + timedelta(hours=hours)
        except Exception:
            return False

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=60.0):
            try:
                cfg = self.repo.sqlite.get_user_settings()
                freq = str(cfg.get("schedule_frequency", "Off"))
                if self._is_due(freq) and not self.is_running:
                    print(f"[Scheduler] Triggering {freq} auto-sync...", flush=True)
                    res = self.run_sync(cfg)
                    kept_count = res.get("kept", 0)
                    print(f"[Scheduler] Completed: {kept_count} kept.", flush=True)
            except Exception as e:
                print(f"[Scheduler Warning] {e}", flush=True)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._loop, name="distillai-sync-scheduler", daemon=True
        )
        self._thread.start()
