#!/usr/bin/env bash
set -euo pipefail

targets=(
    src/distillai
    frontend
    serving
)

echo "=== 1/4 Running ruff check & format ==="
ruff check --fix "${targets[@]}"
ruff format "${targets[@]}"

echo "=== 2/4 Running mypy ==="
mypy "${targets[@]}"

echo "=== 3/4 Validating TOML configs ==="
python3 - <<'PY'
import tomllib
from pathlib import Path

files = [Path("pyproject.toml"), *sorted(Path("config").glob("*.toml"))]
for path in files:
    with open(path, "rb") as f:
        tomllib.load(f)
    print(f"  OK: {path}")
PY

echo "=== 4/4 Running package & config smoke check ==="
PYTHONPATH="src:." python3 - <<'PY'
from distillai.config import AppConfig
from distillai.llm.factory import LLMFactory

cfg = AppConfig()
assert cfg.supported_platforms, "supported_platforms is empty"
assert cfg.default_sources, "default_sources is empty"
assert cfg.timeline_days, "timeline_days is empty"
print(f"  OK: AppConfig loaded ({len(cfg.default_sources)} sources, data_dir={cfg.data_dir})")
print(f"  OK: Providers detected -> {[p[0] for p in LLMFactory(cfg).get_dynamic_providers()]}")
PY

echo "✅ All sanity checks passed."