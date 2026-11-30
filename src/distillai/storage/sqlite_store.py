import contextlib
import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from typing import Any

from distillai.config import AppConfig


class SQLiteStore:
    """Thread-safe SQLite WAL store for sources, items, votes, and settings."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.db_path = str(config.sqlite_path)
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE,
                    platform TEXT DEFAULT 'Other',
                    source_type TEXT,
                    url TEXT,
                    category TEXT DEFAULT 'General',
                    trust_score REAL DEFAULT 0.75,
                    active INTEGER DEFAULT 1
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS items (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    url TEXT,
                    source_name TEXT,
                    platform TEXT DEFAULT 'Other',
                    category TEXT,
                    resource_type TEXT DEFAULT 'News',
                    raw_content TEXT,
                    summary TEXT,
                    why_it_matters TEXT,
                    tags TEXT,
                    relevance_score REAL,
                    research_depth_score REAL DEFAULT 5.0,
                    virality_score REAL DEFAULT 5.0,
                    community_score REAL DEFAULT 5.0,
                    upvotes INTEGER DEFAULT 0,
                    stars INTEGER DEFAULT 0,
                    likes INTEGER DEFAULT 0,
                    downloads INTEGER DEFAULT 0,
                    comments INTEGER DEFAULT 0,
                    eval_passed INTEGER DEFAULT 1,
                    feedback INTEGER DEFAULT 0,
                    feedback_at REAL DEFAULT 0,
                    published_at TEXT,
                    created_at TEXT
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)

            # Safe column migrations for legacy DBs
            src_cols = {
                row[1] for row in c.execute("PRAGMA table_info(sources)").fetchall()
            }
            if "platform" not in src_cols:
                c.execute(
                    "ALTER TABLE sources ADD COLUMN platform TEXT DEFAULT 'Other'"
                )

            item_cols = {
                row[1] for row in c.execute("PRAGMA table_info(items)").fetchall()
            }
            for col, col_def in [
                ("platform", "TEXT DEFAULT 'Other'"),
                ("resource_type", "TEXT DEFAULT 'News'"),
                ("research_depth_score", "REAL DEFAULT 5.0"),
                ("virality_score", "REAL DEFAULT 5.0"),
                ("community_score", "REAL DEFAULT 5.0"),
                ("upvotes", "INTEGER DEFAULT 0"),
                ("stars", "INTEGER DEFAULT 0"),
                ("likes", "INTEGER DEFAULT 0"),
                ("downloads", "INTEGER DEFAULT 0"),
                ("comments", "INTEGER DEFAULT 0"),
                ("feedback_at", "REAL DEFAULT 0"),
                ("published_at", "TEXT"),
            ]:
                if col not in item_cols:
                    c.execute(f"ALTER TABLE items ADD COLUMN {col} {col_def}")

            c.execute(
                "UPDATE items SET published_at = created_at "
                "WHERE published_at IS NULL OR published_at = ''"
            )

            # Seed/sync TOML sources cleanly (v4 migration)
            migrated_v4 = c.execute(
                "SELECT value FROM meta WHERE key='platform_scope_v4'"
            ).fetchone()
            src_tuples = [
                (
                    s["name"],
                    s["platform"],
                    s["source_type"],
                    s["url"],
                    s["category"],
                    s["trust_score"],
                    s["active"],
                )
                for s in self.config.default_sources
            ]
            if not migrated_v4:
                c.execute("UPDATE sources SET active = 0")
                c.execute(
                    "DELETE FROM sources WHERE name IN ("
                    "'NeurIPS 2026 (OpenReview)', "
                    "'ICML 2026 (OpenReview)', "
                    "'OpenReview (ICML/NeurIPS)', "
                    "'LMSYS / Arena Benchmarks')"
                )
                for tup in src_tuples:
                    c.execute(
                        """
                        INSERT INTO sources (
                            name, platform, source_type, url,
                            category, trust_score, active
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(name) DO UPDATE SET
                            platform=excluded.platform,
                            source_type=excluded.source_type,
                            url=excluded.url,
                            category=excluded.category,
                            active=excluded.active
                        """,
                        tup,
                    )
                c.execute(
                    "REPLACE INTO meta (key, value) VALUES ('platform_scope_v4', '1')"
                )
            else:
                c.executemany(
                    "INSERT OR IGNORE INTO sources "
                    "(name, platform, source_type, url, category, "
                    "trust_score, active) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    src_tuples,
                )

            c.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('persona_rules', '')"
            )
            c.execute(
                "INSERT OR IGNORE INTO meta (key, value) "
                "VALUES ('votes_since_persona', '0')"
            )
            c.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('user_settings', ?)",
                (json.dumps(self.config.default_settings),),
            )
            conn.commit()
            conn.close()

    def get_user_settings(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT value FROM meta WHERE key='user_settings'"
            ).fetchone()
            conn.close()
        merged = self.config.default_settings
        if row and row[0]:
            with contextlib.suppress(Exception):
                merged.update(json.loads(row[0]))
        return merged

    def save_user_settings(self, settings: dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "REPLACE INTO meta (key, value) VALUES ('user_settings', ?)",
                (json.dumps(settings),),
            )
            conn.commit()
            conn.close()

    def get_sources(self, only_supported: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            conn.row_factory = sqlite3.Row
            if only_supported:
                plats = self.config.supported_platforms
                placeholders = ",".join("?" for _ in plats)
                rows = conn.execute(
                    "SELECT * FROM sources WHERE platform IN ("  # noqa: S608
                    + placeholders
                    + ") ORDER BY active DESC, platform ASC, trust_score DESC",
                    plats,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sources ORDER BY active DESC, trust_score DESC"
                ).fetchall()
            conn.close()
        return [dict(r) for r in rows]

    def add_source(
        self,
        name: str,
        platform: str,
        source_type: str,
        url: str,
        *,
        category: str,
        active: int = 1,
    ) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "INSERT OR REPLACE INTO sources "
                "(name, platform, source_type, url, category, "
                "trust_score, active) VALUES (?, ?, ?, ?, ?, 0.75, ?)",
                (name, platform, source_type, url, category, active),
            )
            conn.commit()
            conn.close()

    def toggle_source(self, source_id: int, active: bool) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "UPDATE sources SET active=? WHERE id=?",
                (1 if active else 0, source_id),
            )
            conn.commit()
            conn.close()

    def save_item(self, item: dict[str, Any]) -> None:
        now_iso = datetime.now(UTC).isoformat()
        pub_iso = item.get("published_at") or now_iso
        with self._lock:
            conn = self._connect()
            existing = conn.execute(
                "SELECT feedback, feedback_at FROM items WHERE id=?", (item["id"],)
            ).fetchone()
            fb_val = existing[0] if existing else 0
            fb_at = existing[1] if existing else 0.0
            conn.execute(
                """
                INSERT OR REPLACE INTO items
                (id, title, url, source_name, platform, category,
                 resource_type, raw_content, summary, why_it_matters,
                 tags, relevance_score, research_depth_score,
                 virality_score, community_score,
                 upvotes, stars, likes, downloads, comments, eval_passed,
                 feedback, feedback_at, published_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    item["id"],
                    item["title"],
                    item["url"],
                    item["source_name"],
                    item.get("platform", "Other"),
                    item.get("category", "General"),
                    item.get("resource_type", "News"),
                    item["raw_content"],
                    item["summary"],
                    item["why_it_matters"],
                    ",".join(item["tags"]),
                    item["relevance_score"],
                    float(item.get("research_depth_score", item["relevance_score"])),
                    float(item.get("virality_score", 5.0)),
                    float(item.get("community_score", 5.0)),
                    int(item.get("upvotes", 0)),
                    int(item.get("stars", 0)),
                    int(item.get("likes", 0)),
                    int(item.get("downloads", 0)),
                    int(item.get("comments", 0)),
                    1 if item.get("eval_passed", True) else 0,
                    fb_val,
                    fb_at,
                    pub_iso,
                    now_iso,
                ),
            )
            conn.commit()
            conn.close()

    def count_items(self) -> int:
        with self._lock:
            conn = self._connect()
            cnt = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            conn.close()
        return int(cnt)

    def get_all_items(self, min_score: float | None = None) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            conn.row_factory = sqlite3.Row
            if min_score is None:
                rows = conn.execute("SELECT * FROM items").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM items WHERE relevance_score >= ?", (min_score,)
                ).fetchall()
            conn.close()
        return [dict(r) for r in rows]

    def record_vote(
        self, item_id: str, vote: int
    ) -> tuple[bool, bool, dict[str, Any] | None]:
        now_ts = time.time()
        refresh_every = int(self.config.agent["persona_refresh_every"])
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT title, summary, source_name, feedback FROM items WHERE id=?",
                (item_id,),
            ).fetchone()
            if not row:
                conn.close()
                return False, False, None

            title, summary, source_name, old_vote = row
            old_vote = old_vote or 0
            if old_vote == vote:
                conn.close()
                return False, False, None

            def delta(v: int) -> float:
                return 0.03 if v > 0 else (-0.05 if v < 0 else 0.0)

            net_delta = delta(vote) - delta(old_vote)
            conn.execute(
                "UPDATE items SET feedback=?, feedback_at=? WHERE id=?",
                (vote, now_ts, item_id),
            )
            conn.execute(
                "UPDATE sources SET trust_score = "
                "MIN(1.0, MAX(0.2, trust_score + ?)) WHERE name=?",
                (net_delta, source_name),
            )
            c_row = conn.execute(
                "SELECT value FROM meta WHERE key='votes_since_persona'"
            ).fetchone()
            new_count = int(c_row[0]) + 1 if c_row else 1
            conn.execute(
                "REPLACE INTO meta (key, value) VALUES ('votes_since_persona', ?)",
                (str(new_count),),
            )
            conn.commit()
            conn.close()

        payload = {
            "title": title,
            "summary": summary,
            "source_name": source_name,
            "vote": vote,
            "timestamp": now_ts,
        }
        return True, (new_count >= refresh_every), payload

    def get_persona_rules(self) -> str:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT value FROM meta WHERE key='persona_rules'"
            ).fetchone()
            conn.close()
        return row[0] if row and row[0] else ""

    def save_persona_rules(self, rules: str) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                "REPLACE INTO meta (key, value) VALUES ('persona_rules', ?)",
                (rules.strip(),),
            )
            conn.execute(
                "REPLACE INTO meta (key, value) VALUES ('votes_since_persona', '0')"
            )
            conn.commit()
            conn.close()

    def get_recent_feedback_items(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT title, source_name, category, summary, "
                "feedback, feedback_at FROM items "
                "WHERE feedback != 0 ORDER BY feedback_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            conn.close()
        return [dict(r) for r in rows]
