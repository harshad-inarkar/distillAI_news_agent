import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from dotenv import load_dotenv

from distillai.agents.pipeline import DistillPipeline
from distillai.config import AppConfig
from distillai.llm.factory import LLMFactory
from distillai.models import JudgeScore, SyntheticDataset, SyntheticSample
from distillai.storage.repository import DistillRepository


class EvalSuite:
    """Synthetic Signal-vs-Noise benchmark with concurrent LLM-as-a-Judge scoring."""

    def __init__(
        self, pipeline: DistillPipeline, llm_factory: LLMFactory, config: AppConfig
    ):
        self.pipeline = pipeline
        self.llm = llm_factory
        self.cache_path = config.eval_cache_path

    def generate_dataset(
        self, n: int = 6, provider: str | None = None, use_cache: bool = True
    ) -> list[SyntheticSample]:
        if use_cache and self.cache_path.exists():
            with open(self.cache_path) as f:
                return [SyntheticSample(**row) for row in json.load(f)]

        smart_llm = self.llm.get_llm(
            tier="smart",
            provider=provider,
            temperature=0.7,
            max_tokens=1400,
            enable_thinking=False,
        )
        prompt = (
            f"Generate {n} concise synthetic AI news items "
            "(half high-signal, half noise/hype).\n"
            "Keep each raw_content to 2-3 short sentences max.\n"
            "- HIGH SIGNAL (expected_high_signal=True): concrete arXiv papers "
            "with benchmark gains, open-weight model releases, vLLM/inference "
            "repos, NeurIPS papers.\n"
            "- LOW SIGNAL / NOISE (expected_high_signal=False): generic "
            "LinkedIn fluff, clickbait blogs, vague funding PR with no "
            "technical details."
        )
        ds = self.llm.invoke_structured(smart_llm, SyntheticDataset, prompt)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w") as f:
            json.dump([s.model_dump() for s in ds.samples], f, indent=2)
        return ds.samples

    def _eval_one(
        self, args: tuple[int, SyntheticSample, str | None, float]
    ) -> dict[str, Any]:
        idx, s, provider, threshold = args
        judge_llm = self.llm.get_llm(
            tier="smart",
            provider=provider,
            temperature=0.0,
            max_tokens=300,
            enable_thinking=False,
        )
        state = {
            "id": f"eval_{idx}",
            "title": s.title,
            "url": "https://example.com",
            "source_name": s.source_name,
            "platform": "Eval",
            "category": s.category,
            "resource_type": "Paper" if "paper" in s.category.lower() else "News",
            "trust_score": 0.8,
            "raw_content": s.raw_content,
            "settings": {
                "provider": provider,
                "no_filter": True,
                "min_score": threshold,
                "technical_depth": 3,
                "trust_weight": 0.2,
            },
            "is_duplicate": False,
            "relevance_score": 0.0,
            "summary": "",
            "why_it_matters": "",
            "tags": [],
            "eval_passed": False,
            "eval_critique": "",
            "retries": 0,
        }
        graded = self.pipeline.grade_relevance_node(state)
        pred_high = graded["relevance_score"] >= threshold

        faith = density = None
        if pred_high:
            distilled = self.pipeline.distill_node(graded)
            j_prompt = f"""Evaluate this AI news summary against its source.
Source: {s.title} — {s.raw_content}
Summary: {distilled["summary"]}
Why it matters: {distilled["why_it_matters"]}"""
            j_res = self.llm.invoke_structured(judge_llm, JudgeScore, j_prompt)
            faith, density = j_res.faithfulness, j_res.signal_density

        return {
            "expected": s.expected_high_signal,
            "pred_high": pred_high,
            "faith": faith,
            "density": density,
            "row": {
                "Title": s.title[:48],
                "Expected": "Signal" if s.expected_high_signal else "Noise",
                "Score": graded["relevance_score"],
                "Predicted": "Signal" if pred_high else "Noise",
                "Faithfulness (/5)": faith,
                "Density (/5)": density,
            },
        }

    def run(
        self,
        provider: str | None = None,
        threshold: float = 6.5,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        t0 = time.time()
        samples = self.generate_dataset(n=6, provider=provider, use_cache=use_cache)
        workers = (
            1
            if (provider or os.getenv("LLM_PROVIDER") or "").lower() == "openrouter"
            else 4
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(
                pool.map(
                    self._eval_one,
                    [(i, s, provider, threshold) for i, s in enumerate(samples)],
                )
            )

        tp = fp = tn = fn = 0
        faith_scores, density_scores, rows = [], [], []
        for o in outcomes:
            if o["pred_high"] and o["expected"]:
                tp += 1
            elif o["pred_high"] and not o["expected"]:
                fp += 1
            elif not o["pred_high"] and not o["expected"]:
                tn += 1
            else:
                fn += 1
            if o["faith"] is not None:
                faith_scores.append(o["faith"])
                density_scores.append(o["density"])
            rows.append(o["row"])

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        return {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1": round(f1, 2),
            "avg_faithfulness": round(sum(faith_scores) / max(1, len(faith_scores)), 2),
            "avg_signal_density": round(
                sum(density_scores) / max(1, len(density_scores)), 2
            ),
            "elapsed_sec": round(time.time() - t0, 1),
            "rows": rows,
        }


def main() -> None:
    load_dotenv()
    cfg = AppConfig()
    repo = DistillRepository(cfg)
    llm_factory = LLMFactory(cfg)
    pipeline = DistillPipeline(repo, llm_factory)
    suite = EvalSuite(pipeline, llm_factory, cfg)
    res = suite.run()
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
