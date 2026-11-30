import os
import tomllib
from pathlib import Path
from typing import Any


class AppConfig:
    """Single source of truth loading config/*.toml and ensuring data/ exists."""

    def __init__(self, root_dir: str | Path | None = None):
        env_root = os.getenv("DISTILLAI_ROOT")
        self.root_dir = Path(
            root_dir or env_root or self._find_project_root()
        ).resolve()
        self.config_dir = self.root_dir / "config"

        self.app = self._load_toml("app.toml")
        self.sources_cfg = self._load_toml("sources.toml")
        self.topics_cfg = self._load_toml("topics.toml")

        paths = self.app["paths"]
        self.data_dir = (self.root_dir / paths["data_dir"]).resolve()
        self.sqlite_path = (self.root_dir / paths["sqlite_db"]).resolve()
        self.chroma_path = (self.root_dir / paths["chroma_dir"]).resolve()
        self.eval_cache_path = (self.root_dir / paths["eval_cache"]).resolve()
        self.eval_golden_path = (
            self.root_dir / paths.get("eval_golden", "config/eval_golden.json")
        ).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def topic_aliases(self) -> dict[str, list[str]]:
        return dict(self.topics_cfg.get("topic_aliases", {}))

    @property
    def stop_tags(self) -> set[str]:
        return {t.lower() for t in self.topics_cfg.get("stop_tags", [])}

    @staticmethod
    def _find_project_root() -> Path:
        here = Path(__file__).resolve()
        for parent in [here.parent, *here.parents]:
            if (parent / "config" / "app.toml").exists():
                return parent
        return Path.cwd()

    def _load_toml(self, filename: str) -> dict[str, Any]:
        path = self.config_dir / filename
        with open(path, "rb") as f:
            return tomllib.load(f)

    @property
    def agent(self) -> dict[str, Any]:
        return self.app["agent"]

    @property
    def llm(self) -> dict[str, Any]:
        return self.app["llm"]

    @property
    def default_settings(self) -> dict[str, Any]:
        return dict(self.app["defaults"])

    @property
    def timeline_days(self) -> dict[str, int]:
        return dict(self.app["timelines"])

    @property
    def supported_platforms(self) -> list[str]:
        return list(self.sources_cfg["supported_platforms"])

    @property
    def default_sources(self) -> list[dict[str, Any]]:
        return list(self.sources_cfg["sources"])

    @property
    def platform_templates(self) -> dict[str, dict[str, str]]:
        return dict(self.sources_cfg["platform_templates"])

    @property
    def curated_topics(self) -> list[str]:
        return list(self.topics_cfg["curated_topics"])

    @property
    def resource_icons(self) -> dict[str, str]:
        return dict(self.topics_cfg["resource_icons"])

    @property
    def category_hints(self) -> dict[str, list[str]]:
        return dict(self.topics_cfg["category_hints"])
