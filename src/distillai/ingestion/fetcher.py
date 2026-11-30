import hashlib
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any, ClassVar

import feedparser
import requests

from distillai.storage.repository import DistillRepository


class FeedIngestor:
    """Parallel multi-platform feed fetcher with serialized arXiv throttling."""

    HEADERS: ClassVar[dict[str, str]] = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) DistillAI/2.0"
    }

    def __init__(self, repo: DistillRepository):
        self.repo = repo
        self.config = repo.config
        self._arxiv_lock = threading.Lock()
        self._last_arxiv_ts = 0.0

    @staticmethod
    def _make_id(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _entry_published_iso(entry: Any) -> str:
        parsed = entry.get("published_parsed") or entry.get("updated_parsed")
        if parsed:
            try:
                return datetime.fromtimestamp(time.mktime(parsed), tz=UTC).isoformat()
            except Exception:
                pass
        return datetime.now(UTC).isoformat()

    @staticmethod
    def _log_scale(val: int, ref: float) -> float:
        return (
            0.0
            if val <= 0
            else min(10.0, round(10.0 * math.log1p(val) / math.log1p(ref), 2))
        )

    @staticmethod
    def _infer_resource_type(stype: str, platform: str) -> str:
        if stype in ("arxiv", "hf_papers", "openreview", "openalex") or platform in (
            "arXiv",
            "ICML & NeurIPS",
        ):
            return "Paper"
        if stype == "github":
            return "Repo"
        if stype == "hf_models":
            return "Model"
        if platform in ("Reddit", "Hacker News", "LinkedIn"):
            return "Discussion"
        if platform in ("Medium", "Substack") or (
            platform == "Hugging Face" and stype == "rss"
        ):
            return "Blog"
        return "News"

    @staticmethod
    def _reconstruct_abstract(inv_idx: dict[str, list[int]] | None) -> str:
        if not inv_idx:
            return ""
        pos_map = {
            pos: word for word, positions in inv_idx.items() for pos in positions
        }
        return " ".join(pos_map[i] for i in sorted(pos_map))

    def _fetch_single(
        self, src: dict[str, Any], max_per_source: int
    ) -> tuple[str, list[dict[str, Any]], str]:
        stype = src["source_type"]
        platform = src.get("platform", "Other")
        res_type = self._infer_resource_type(stype, platform)
        throttle = float(self.config.agent["arxiv_throttle_sec"])
        items: list[dict[str, Any]] = []

        try:
            if stype in ("arxiv", "rss"):
                if stype == "arxiv":
                    with self._arxiv_lock:
                        wait = throttle - (time.time() - self._last_arxiv_ts)
                        if wait > 0:
                            time.sleep(wait)
                        resp = requests.get(
                            src["url"], headers=self.HEADERS, timeout=15
                        )
                        self._last_arxiv_ts = time.time()
                else:
                    resp = requests.get(src["url"], headers=self.HEADERS, timeout=12)
                resp.raise_for_status()
                feed = feedparser.parse(resp.content)
                for entry in feed.entries[:max_per_source]:
                    url = entry.get("link", "")
                    if not url:
                        continue
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": entry.get("title", "").replace("\n", " ").strip(),
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": src["category"],
                            "resource_type": res_type,
                            "trust_score": src["trust_score"],
                            "published_at": self._entry_published_iso(entry),
                            "upvotes": 0,
                            "stars": 0,
                            "likes": 0,
                            "downloads": 0,
                            "comments": 0,
                            "virality_score": 5.0,
                            "community_score": 5.0,
                            "raw_content": (
                                entry.get("summary", "") or entry.get("description", "")
                            )[:1600],
                        }
                    )

            elif stype == "hf_papers":
                resp = requests.get(src["url"], headers=self.HEADERS, timeout=12)
                resp.raise_for_status()
                for entry in resp.json()[:max_per_source]:
                    paper = entry.get("paper", {})
                    url = f"https://huggingface.co/papers/{paper.get('id', '')}"
                    upvotes = int(
                        paper.get("upvotes", 0) or entry.get("numUpvotes", 0) or 0
                    )
                    comments = int(entry.get("numComments", 0) or 0)
                    com_score = self._log_scale(upvotes + comments * 2, 150)
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": paper.get("title", "").strip(),
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": src["category"],
                            "resource_type": "Paper",
                            "trust_score": src["trust_score"],
                            "published_at": paper.get("publishedAt")
                            or entry.get("publishedAt")
                            or datetime.now(UTC).isoformat(),
                            "upvotes": upvotes,
                            "stars": 0,
                            "likes": 0,
                            "downloads": 0,
                            "comments": comments,
                            "virality_score": max(4.5, com_score),
                            "community_score": max(4.5, com_score),
                            "raw_content": (paper.get("summary", "") or "")[:1600],
                        }
                    )

            elif stype == "hf_models":
                resp = requests.get(src["url"], headers=self.HEADERS, timeout=12)
                resp.raise_for_status()
                for m in resp.json()[:max_per_source]:
                    mid = m.get("id", "")
                    if not mid:
                        continue
                    url = f"https://huggingface.co/{mid}"
                    likes = int(m.get("likes", 0) or 0)
                    downloads = int(m.get("downloads", 0) or 0)
                    pub_iso = (
                        m.get("lastModified")
                        or m.get("createdAt")
                        or datetime.now(UTC).isoformat()
                    )
                    com_score = round(
                        0.5 * self._log_scale(likes, 1000)
                        + 0.5 * self._log_scale(downloads, 100000),
                        2,
                    )
                    tags = ", ".join(m.get("tags", [])[:8])
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": f"HF Model Release: {mid}",
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": src["category"],
                            "resource_type": "Model",
                            "trust_score": src["trust_score"],
                            "published_at": pub_iso,
                            "upvotes": 0,
                            "stars": 0,
                            "likes": likes,
                            "downloads": downloads,
                            "comments": 0,
                            "virality_score": max(5.0, com_score),
                            "community_score": max(5.0, com_score),
                            "raw_content": (
                                f"Pipeline: {m.get('pipeline_tag')} | Likes: {likes} | "
                                f"Downloads: {downloads} | Last Modified: {pub_iso} | "
                                f"Tags: {tags}"
                            ),
                        }
                    )

            elif stype == "github":
                headers = {**self.HEADERS, "Accept": "application/vnd.github+json"}
                if token := os.getenv("GITHUB_TOKEN"):
                    headers["Authorization"] = f"Bearer {token}"
                resp = requests.get(src["url"], headers=headers, timeout=12)
                resp.raise_for_status()
                for repo in resp.json().get("items", [])[:max_per_source]:
                    url = repo.get("html_url", "")
                    stars = int(repo.get("stargazers_count", 0) or 0)
                    forks = int(repo.get("forks_count", 0) or 0)
                    com_score = self._log_scale(stars + forks * 3, 15000)
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": repo["full_name"],
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": src["category"],
                            "resource_type": "Repo",
                            "trust_score": src["trust_score"],
                            "published_at": repo.get("pushed_at")
                            or repo.get("updated_at")
                            or datetime.now(UTC).isoformat(),
                            "upvotes": 0,
                            "stars": stars,
                            "likes": 0,
                            "downloads": 0,
                            "comments": forks,
                            "virality_score": max(4.5, com_score),
                            "community_score": max(4.5, com_score),
                            "raw_content": (
                                f"Stars: {stars} | Forks: {forks} | "
                                f"Language: {repo.get('language')} | "
                                f"Topics: {repo.get('topics', [])} | "
                                f"{repo.get('description', '')}"
                            ),
                        }
                    )

            elif stype == "hn":
                resp = requests.get(src["url"], headers=self.HEADERS, timeout=12)
                resp.raise_for_status()
                for hit in resp.json().get("hits", [])[:max_per_source]:
                    url = (
                        hit.get("url")
                        or f"https://news.ycombinator.com/item?id={hit['objectID']}"
                    )
                    pts = int(hit.get("points", 0) or 0)
                    cmts = int(hit.get("num_comments", 0) or 0)
                    vir = self._log_scale(pts + cmts * 2, 400)
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": hit.get("title", ""),
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": src["category"],
                            "resource_type": "Discussion",
                            "trust_score": src["trust_score"],
                            "published_at": hit.get("created_at")
                            or datetime.now(UTC).isoformat(),
                            "upvotes": pts,
                            "stars": 0,
                            "likes": 0,
                            "downloads": 0,
                            "comments": cmts,
                            "virality_score": max(4.0, vir),
                            "community_score": max(4.0, vir),
                            "raw_content": (
                                f"HN Points: {pts} | Comments: {cmts} | "
                                f"{hit.get('story_text') or hit.get('title', '')}"
                            ),
                        }
                    )
            elif stype == "openalex":
                oa_headers = {
                    "User-Agent": "DistillAI/2.0 (mailto:distillai@local.dev)"
                }
                resp = requests.get(src["url"], headers=oa_headers, timeout=12)
                resp.raise_for_status()
                for work in resp.json().get("results", [])[:max_per_source]:
                    title = (
                        work.get("display_name") or work.get("title") or ""
                    ).strip()
                    loc = work.get("primary_location") or {}
                    url = (
                        loc.get("landing_page_url")
                        or work.get("doi")
                        or work.get("id", "")
                    )
                    if not title or not url:
                        continue
                    cites = int(work.get("cited_by_count", 0) or 0)
                    pub_date = work.get("publication_date") or datetime.now(
                        UTC
                    ).strftime("%Y-%m-%d")
                    abstract = self._reconstruct_abstract(
                        work.get("abstract_inverted_index")
                    )
                    venue = (loc.get("source") or {}).get("display_name") or src["name"]
                    com_score = self._log_scale(cites, 100)
                    items.append(
                        {
                            "id": self._make_id(url),
                            "title": title,
                            "url": url,
                            "source_name": src["name"],
                            "platform": platform,
                            "category": "Papers",
                            "resource_type": "Paper",
                            "trust_score": src["trust_score"],
                            "published_at": f"{pub_date}T00:00:00+00:00",
                            "upvotes": cites,
                            "stars": 0,
                            "likes": 0,
                            "downloads": 0,
                            "comments": 0,
                            "virality_score": max(5.5, com_score),
                            "community_score": max(5.5, com_score),
                            "raw_content": (
                                f"Venue: {venue} | Citations: {cites} | "
                                f"{abstract[:1500]}"
                            ),
                        }
                    )

            return src["name"], items, f"OK ({len(items)} items)"
        except Exception as e:
            err = f"ERROR: {str(e)[:90]}"
            print(f"[Ingest Warning] {src['name']}: {err}", flush=True)
            return src["name"], [], err

    def fetch_all(
        self, max_per_source: int = 3, block_keywords: str = ""
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        sources = [
            s
            for s in self.repo.sqlite.get_sources(only_supported=True)
            if s["active"] == 1
        ]
        block_kws = [k.strip().lower() for k in block_keywords.split(",") if k.strip()]
        raw_items: list[dict[str, Any]] = []
        report: dict[str, str] = {}
        seen_ids = set()

        max_workers = int(self.config.agent["ingest_max_workers"])
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self._fetch_single, src, max_per_source): src["name"]
                for src in sources
            }
            for fut in as_completed(futures):
                sname, items, status = fut.result()
                report[sname] = status
                for item in items:
                    if item["id"] in seen_ids:
                        continue
                    haystack = f"{item['title']} {item['raw_content']}".lower()
                    if any(bk in haystack for bk in block_kws):
                        continue
                    seen_ids.add(item["id"])
                    raw_items.append(item)

        return raw_items, report
