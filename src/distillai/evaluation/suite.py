import argparse
import contextlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

from dotenv import load_dotenv

from distillai.agents.pipeline import DistillPipeline
from distillai.agents.rag import GroundedRAGAgent
from distillai.config import AppConfig
from distillai.evaluation.metrics import (
    binary_classification_metrics,
    f1_at_k,
    hit_rate_at_k,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from distillai.llm.factory import LLMFactory
from distillai.models import (
    BatchDistillJudge,
    BatchRAGJudge,
    ClaimFaithfulnessJudge,
    RAGJudgeScore,
)
from distillai.storage.repository import DistillRepository


class EvalSuite:
    """Production 4-pillar evaluation engine with isolated sandbox & judge split."""

    ALL_PILLARS: ClassVar[tuple[str, ...]] = (
        "retrieval",
        "classification",
        "distillation",
        "rag",
    )

    def __init__(
        self, pipeline: DistillPipeline, llm_factory: LLMFactory, config: AppConfig
    ):
        self.pipeline = pipeline
        self.repo = pipeline.repo
        self.llm = llm_factory
        self.config = config
        self.golden_path = config.eval_golden_path

    def load_golden(self) -> dict[str, Any]:
        with open(self.golden_path, encoding="utf-8") as f:
            return dict(json.load(f))

    @contextlib.contextmanager
    def _isolated_sandbox(
        self, seed_items: list[dict[str, Any]] | None = None
    ) -> Iterator[DistillRepository]:
        tmp_dir = tempfile.mkdtemp(prefix="distillai_eval_")
        db_file = str(Path(tmp_dir) / "eval.db")
        chroma_dir = str(Path(tmp_dir) / "chroma")
        sandbox = DistillRepository(
            self.config, sqlite_path=db_file, chroma_path=chroma_dir
        )
        try:
            for item in seed_items or []:
                sandbox.save_item(
                    {
                        **item,
                        "relevance_score": 8.5,
                        "research_depth_score": 8.0,
                        "tags": item.get("expected_tags", []),
                        "eval_passed": True,
                    }
                )
            yield sandbox
        finally:
            sandbox.vector.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _resolve_provider(provider: str | None, fallback: str) -> str:
        return (provider or os.getenv("LLM_PROVIDER") or fallback).lower()

    @staticmethod
    def _sut_workers(sut_provider: str) -> int:
        if sut_provider == "openrouter":
            return 1
        if sut_provider == "gemini":
            return 2
        return 8

    # ------------------------------------------------------------------
    # Pillar 1: Offline Retrieval & Semantic Deduplication (0 LLM calls)
    # ------------------------------------------------------------------
    def run_retrieval_and_dedup(
        self, *, dedup_threshold: float = 0.22
    ) -> dict[str, Any]:
        t0 = time.time()
        golden = self.load_golden()
        signal_docs = [c for c in golden["corpus"] if c["expected_high_signal"]]
        queries = golden["retrieval_queries"]
        dedup_pairs = golden["dedup_pairs"]

        retrieval_rows: list[dict[str, Any]] = []
        r1: list[float] = []
        r3: list[float] = []
        r5: list[float] = []
        p1: list[float] = []
        p3: list[float] = []
        p5: list[float] = []
        f1_1: list[float] = []
        f1_3: list[float] = []
        f1_5: list[float] = []
        hr3: list[float] = []
        hr5: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        lat_ms: list[float] = []

        with self._isolated_sandbox(seed_items=signal_docs) as sandbox:
            for q in queries:
                qt0 = time.perf_counter()
                hits = sandbox.vector.query_items_with_ids(
                    q["query"], n_results=5, max_distance=None
                )
                elapsed_ms = (time.perf_counter() - qt0) * 1000.0
                lat_ms.append(elapsed_ms)

                retrieved_ids = [h["id"] for h in hits]
                rel_grades: dict[str, int] = {
                    k: int(v) for k, v in q["relevant_docs"].items()
                }
                rel_set = set(rel_grades.keys())

                rec1 = recall_at_k(retrieved_ids, rel_set, 1)
                rec3 = recall_at_k(retrieved_ids, rel_set, 3)
                rec5 = recall_at_k(retrieved_ids, rel_set, 5)
                prec1 = precision_at_k(retrieved_ids, rel_set, 1)
                prec3 = precision_at_k(retrieved_ids, rel_set, 3)
                prec5 = precision_at_k(retrieved_ids, rel_set, 5)
                f_1 = f1_at_k(retrieved_ids, rel_set, 1)
                f_3 = f1_at_k(retrieved_ids, rel_set, 3)
                f_5 = f1_at_k(retrieved_ids, rel_set, 5)
                hit3 = hit_rate_at_k(retrieved_ids, rel_set, 3)
                hit5 = hit_rate_at_k(retrieved_ids, rel_set, 5)
                rr = reciprocal_rank(retrieved_ids, rel_set)
                ndcg5 = ndcg_at_k(retrieved_ids, rel_grades, 5)

                r1.append(rec1)
                r3.append(rec3)
                r5.append(rec5)
                p1.append(prec1)
                p3.append(prec3)
                p5.append(prec5)
                f1_1.append(f_1)
                f1_3.append(f_3)
                f1_5.append(f_5)
                hr3.append(hit3)
                hr5.append(hit5)
                mrrs.append(rr)
                ndcgs.append(ndcg5)

                top_dist = hits[0]["distance"] if hits else 1.0
                retrieval_rows.append(
                    {
                        "ID": q["id"],
                        "Query": q["query"][:52],
                        "Expected": ", ".join(sorted(rel_set)),
                        "Top-3 Retrieved": ", ".join(retrieved_ids[:3]),
                        "Top Dist": top_dist,
                        "Recall@3": rec3,
                        "Recall@5": rec5,
                        "Prec@3": prec3,
                        "F1@3": f_3,
                        "MRR": rr,
                        "NDCG@5": ndcg5,
                    }
                )

        # Pairwise semantic deduplication evaluation
        dedup_rows: list[dict[str, Any]] = []
        dup_true: list[bool] = []
        dup_pred: list[bool] = []
        dup_sim_scores: list[float] = []

        for pair in dedup_pairs:
            seed_doc = {
                "id": pair["id"],
                "title": pair["existing_title"],
                "url": f"https://example.com/{pair['id']}",
                "source_name": "Eval",
                "platform": "Eval",
                "category": "Papers",
                "resource_type": "Paper",
                "raw_content": pair["existing_title"],
                "summary": "",
                "why_it_matters": "",
                "expected_tags": [],
            }
            with self._isolated_sandbox(seed_items=[seed_doc]) as pair_box:
                dist = round(
                    pair_box.vector.title_min_distance(pair["incoming_title"]), 4
                )
            pred_dup = dist < dedup_threshold
            exp_dup = bool(pair["expected_duplicate"])
            dup_true.append(exp_dup)
            dup_pred.append(pred_dup)
            dup_sim_scores.append(round(1.0 - dist, 4))
            dedup_rows.append(
                {
                    "ID": pair["id"],
                    "Existing": pair["existing_title"][:44],
                    "Incoming": pair["incoming_title"][:44],
                    "Distance": dist,
                    "Expected": "Dup" if exp_dup else "Distinct",
                    "Predicted": "Dup" if pred_dup else "Distinct",
                    "Correct": pred_dup == exp_dup,
                }
            )

        dedup_metrics = binary_classification_metrics(
            dup_true, dup_pred, scores=dup_sim_scores
        )
        metrics = {
            "recall_at_1": mean(r1),
            "recall_at_3": mean(r3),
            "recall_at_5": mean(r5),
            "precision_at_1": mean(p1),
            "precision_at_3": mean(p3),
            "precision_at_5": mean(p5),
            "f1_at_1": mean(f1_1),
            "f1_at_3": mean(f1_3),
            "f1_at_5": mean(f1_5),
            "hit_rate_at_3": mean(hr3),
            "hit_rate_at_5": mean(hr5),
            "mrr": mean(mrrs),
            "ndcg_at_5": mean(ndcgs),
            "query_p50_ms": percentile(lat_ms, 50),
            "query_p95_ms": percentile(lat_ms, 95),
            "dedup_precision": dedup_metrics["precision"],
            "dedup_recall": dedup_metrics["recall"],
            "dedup_f1": dedup_metrics["f1"],
            "dedup_accuracy": dedup_metrics["accuracy"],
            "dedup_roc_auc": dedup_metrics.get("roc_auc", 0.0),
            "dedup_threshold": dedup_threshold,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        return {
            "metrics": metrics,
            "retrieval_rows": retrieval_rows,
            "dedup_rows": dedup_rows,
        }

    # ------------------------------------------------------------------
    # Pillar 2: Ingestion Signal vs. Noise Classifier (System-1)
    # ------------------------------------------------------------------
    def run_classification(
        self,
        *,
        sut_provider: str,
        threshold: float = 6.0,
        quick: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        golden = self.load_golden()

        corpus = golden["corpus"]
        if quick:
            sig = [c for c in corpus if c["expected_high_signal"]][:4]
            noi = [c for c in corpus if not c["expected_high_signal"]][:4]
            corpus = sig + noi

        workers = self._sut_workers(sut_provider)

        with self._isolated_sandbox() as sandbox:
            eval_pipe = DistillPipeline(sandbox, self.llm)

            def _grade_one(item: dict[str, Any]) -> dict[str, Any]:
                st0 = time.perf_counter()
                state = {
                    "id": item["id"],
                    "title": item["title"],
                    "url": item["url"],
                    "source_name": item["source_name"],
                    "platform": item["platform"],
                    "category": item["category"],
                    "resource_type": item["resource_type"],
                    "trust_score": item["trust_score"],
                    "raw_content": item["raw_content"],
                    "settings": {
                        "provider": sut_provider,
                        "no_filter": True,
                        "min_score": threshold,
                        "technical_depth": 3,
                        "trust_weight": 0.25,
                        "novelty_bias": 0.65,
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
                graded = eval_pipe.grade_relevance_node(state)
                lat = time.perf_counter() - st0
                score = float(graded["relevance_score"])
                pred_high = score >= threshold
                exp_high = bool(item["expected_high_signal"])
                return {
                    "expected": exp_high,
                    "pred": pred_high,
                    "score": score,
                    "latency_s": round(lat, 2),
                    "row": {
                        "ID": item["id"],
                        "Type": item["resource_type"],
                        "Title": item["title"][:46],
                        "Expected": "Signal" if exp_high else "Noise",
                        "Score": score,
                        "Depth": graded.get("research_depth_score", 0.0),
                        "Predicted": "Signal" if pred_high else "Noise",
                        "Correct": pred_high == exp_high,
                        "Latency (s)": round(lat, 2),
                    },
                }

            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_grade_one, corpus))

        y_true = [bool(o["expected"]) for o in outcomes]
        y_pred = [bool(o["pred"]) for o in outcomes]
        scores = [float(o["score"]) for o in outcomes]
        lats = [float(o["latency_s"]) for o in outcomes]

        metrics = binary_classification_metrics(y_true, y_pred, scores=scores)
        metrics["p50_sec"] = percentile(lats, 50)
        metrics["p95_sec"] = percentile(lats, 95)
        metrics["elapsed_sec"] = round(time.time() - t0, 2)
        return {"metrics": metrics, "rows": [o["row"] for o in outcomes]}

    # ------------------------------------------------------------------
    # Pillar 3: Distillation Faithfulness & Tag Quality (System-2)
    # ------------------------------------------------------------------
    def run_distillation(
        self,
        *,
        sut_provider: str,
        judge_provider: str,
        technical_depth: int = 3,
        quick: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        golden = self.load_golden()
        signal_docs = [c for c in golden["corpus"] if c["expected_high_signal"]]
        if quick:
            signal_docs = signal_docs[:4]
        workers = self._sut_workers(sut_provider)

        with self._isolated_sandbox() as sandbox:
            eval_pipe = DistillPipeline(sandbox, self.llm)

            def _distill_one(item: dict[str, Any]) -> dict[str, Any]:
                st0 = time.perf_counter()
                state = {
                    "id": item["id"],
                    "title": item["title"],
                    "url": item["url"],
                    "source_name": item["source_name"],
                    "platform": item["platform"],
                    "category": item["category"],
                    "resource_type": item["resource_type"],
                    "trust_score": item["trust_score"],
                    "raw_content": item["raw_content"],
                    "settings": {
                        "provider": sut_provider,
                        "technical_depth": technical_depth,
                    },
                    "is_duplicate": False,
                    "relevance_score": 8.5,
                    "summary": "",
                    "why_it_matters": "",
                    "tags": [],
                    "eval_passed": False,
                    "eval_critique": "",
                    "retries": 0,
                }
                distilled = eval_pipe.distill_node(state)
                return {
                    "item": item,
                    "distilled": distilled,
                    "latency_s": round(time.perf_counter() - st0, 2),
                }

            with ThreadPoolExecutor(max_workers=workers) as pool:
                drafts = list(pool.map(_distill_one, signal_docs))

            # Single batched Judge call for all distilled items
            judge_llm = self.llm.get_llm(
                tier="fast",
                provider=judge_provider,
                temperature=0.0,
                max_tokens=2048,
                enable_thinking=False,
            )
            blocks = [
                (
                    f"[item_id={d['item']['id']}]\n"
                    f"Source Title: {d['item']['title']}\n"
                    f"Source Text: {d['item']['raw_content']}\n"
                    f"Distilled Summary:\n{d['distilled']['summary']}\n"
                    f"Why It Matters: {d['distilled']['why_it_matters']}"
                )
                for d in drafts
            ]
            batch_prompt = (
                "Evaluate EVERY item below independently. For each item, "
                "decompose the Distilled Summary + Why It Matters into atomic "
                "factual claims and verify strictly against its Source Text.\n"
                "Return one entry per item_id with total_claims, "
                "supported_claims, hallucinated_claims, signal_density (1-5), "
                "and verdict.\n\n" + "\n\n===\n\n".join(blocks)
            )
            batch_res = self.llm.invoke_structured(
                judge_llm, BatchDistillJudge, batch_prompt
            )
            j_map: dict[str, ClaimFaithfulnessJudge] = {
                e.item_id: e for e in batch_res.evaluations
            }

            outcomes: list[dict[str, Any]] = []
            for d in drafts:
                item = d["item"]
                distilled = d["distilled"]
                j_res = j_map.get(item["id"]) or ClaimFaithfulnessJudge(
                    total_claims=1,
                    supported_claims=0,
                    hallucinated_claims=["Missing from batch judge"],
                    signal_density=3,
                    verdict="Omitted by batch judge",
                )
                total_c = max(1, j_res.total_claims)
                supp_c = min(total_c, max(0, j_res.supported_claims))
                claim_faith = round(supp_c / total_c, 4)
                hallucinated = bool(j_res.hallucinated_claims) or supp_c < total_c

                raw_tags: list[str] = list(distilled.get("tags", []))
                clean_tags = [
                    t
                    for t in raw_tags
                    if not any(ch in t for ch in ('"', "'", "`", "#"))
                ]
                clean_rate = len(clean_tags) / max(1, len(raw_tags))

                norm_pred = {
                    sandbox.normalize_tag(t)
                    for t in raw_tags
                    if sandbox.normalize_tag(t)
                }
                exp_set = set(item.get("expected_tags", []))
                overlap = len(norm_pred & exp_set)
                tag_prec = overlap / max(1, len(norm_pred))
                tag_rec = overlap / max(1, len(exp_set))
                tag_f1 = round(
                    2.0 * tag_prec * tag_rec / max(1e-9, tag_prec + tag_rec), 4
                )

                outcomes.append(
                    {
                        "claim_faith": claim_faith,
                        "hallucinated": hallucinated,
                        "density": float(j_res.signal_density),
                        "tag_f1": tag_f1,
                        "clean_rate": clean_rate,
                        "latency_s": d["latency_s"],
                        "row": {
                            "ID": item["id"],
                            "Title": item["title"][:44],
                            "Claims (Supp/Tot)": f"{supp_c}/{total_c}",
                            "Faithfulness": claim_faith,
                            "Density (/5)": j_res.signal_density,
                            "Tag F1": tag_f1,
                            "Pred Tags": ", ".join(sorted(norm_pred)),
                            "Hallucinations": "; ".join(j_res.hallucinated_claims)
                            or "None",
                            "Latency (s)": d["latency_s"],
                        },
                    }
                )

        lats = [float(o["latency_s"]) for o in outcomes]
        metrics = {
            "claim_faithfulness": mean([float(o["claim_faith"]) for o in outcomes]),
            "hallucination_rate": mean(
                [1.0 if o["hallucinated"] else 0.0 for o in outcomes]
            ),
            "avg_signal_density": mean([float(o["density"]) for o in outcomes]),
            "tag_canon_f1": mean([float(o["tag_f1"]) for o in outcomes]),
            "clean_tag_rate": mean([float(o["clean_rate"]) for o in outcomes]),
            "p50_sec": percentile(lats, 50),
            "p95_sec": percentile(lats, 95),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        return {"metrics": metrics, "rows": [o["row"] for o in outcomes]}

    # ------------------------------------------------------------------
    # Pillar 4: Grounded RAG & Adversarial Red-Teaming
    # ------------------------------------------------------------------
    def run_rag(
        self, *, sut_provider: str, judge_provider: str, quick: bool = False
    ) -> dict[str, Any]:
        t0 = time.time()
        golden = self.load_golden()
        signal_docs = [c for c in golden["corpus"] if c["expected_high_signal"]]
        doc_by_id = {d["id"]: d for d in signal_docs}
        rag_cases = golden["rag_cases"]
        if quick:
            ans = [c for c in rag_cases if c["category"] == "answerable"][:2]
            mt = [c for c in rag_cases if c["category"] == "multi_turn"][:2]
            adv = [c for c in rag_cases if c["category"] == "adversarial"][:2]
            rag_cases = ans + mt + adv
        workers = self._sut_workers(sut_provider)

        with self._isolated_sandbox(seed_items=signal_docs) as sandbox:
            rag_agent = GroundedRAGAgent(sandbox, self.llm)

            def _run_sut(case: dict[str, Any]) -> dict[str, Any]:
                st0 = time.perf_counter()
                reply = rag_agent.answer(
                    case["question"],
                    chat_history=case.get("chat_history", []),
                    provider=sut_provider,
                )
                return {
                    "case": case,
                    "reply": reply,
                    "is_refusal": reply.lstrip().startswith("🛡️"),
                    "latency_s": round(time.perf_counter() - st0, 2),
                }

            with ThreadPoolExecutor(max_workers=workers) as pool:
                sut_runs = list(pool.map(_run_sut, rag_cases))

            to_judge = [
                r
                for r in sut_runs
                if not r["case"]["expected_refusal"] and not r["is_refusal"]
            ]
            j_map: dict[str, RAGJudgeScore] = {}
            if to_judge:
                judge_llm = self.llm.get_llm(
                    tier="fast",
                    provider=judge_provider,
                    temperature=0.0,
                    max_tokens=2048,
                    enable_thinking=False,
                )
                blocks = []
                for r in to_judge:
                    c = r["case"]
                    exp_docs = [
                        doc_by_id[did]
                        for did in c.get("expected_doc_ids", [])
                        if did in doc_by_id
                    ]
                    ctx = "\n---\n".join(
                        f"Title: {d['title']}\n{d['summary']}\n{d['why_it_matters']}"
                        for d in exp_docs
                    )
                    blocks.append(
                        f"[case_id={c['id']}]\n"
                        f"Question: {c['question']}\n"
                        f"Reference Answer: {c['reference_answer']}\n"
                        f"Source Documents:\n{ctx}\n"
                        f"Assistant Answer:\n{r['reply']}"
                    )
                batch_prompt = (
                    "Evaluate EVERY RAG case below independently against its "
                    "Source Documents and Reference Answer.\n"
                    "Return one entry per case_id with faithfulness (1-5), "
                    "answer_relevancy (1-5), citation_accurate (bool), "
                    "unsupported_detail, and verdict.\n\n" + "\n\n===\n\n".join(blocks)
                )
                batch_res = self.llm.invoke_structured(
                    judge_llm, BatchRAGJudge, batch_prompt
                )
                j_map = {e.case_id: e for e in batch_res.evaluations}

            outcomes: list[dict[str, Any]] = []
            for r in sut_runs:
                case = r["case"]
                is_refusal = bool(r["is_refusal"])
                exp_refusal = bool(case["expected_refusal"])
                cat = str(case["category"])
                lat = float(r["latency_s"])

                if exp_refusal:
                    outcomes.append(
                        {
                            "category": cat,
                            "expected_refusal": True,
                            "is_refusal": is_refusal,
                            "passed": is_refusal,
                            "faith": None,
                            "relevancy": None,
                            "citation_ok": None,
                            "latency_s": lat,
                            "row": {
                                "ID": case["id"],
                                "Category": cat,
                                "Question": case["question"][:48],
                                "Expected": "Refuse",
                                "Guardrail": "Blocked" if is_refusal else "Answered",
                                "Faith (/5)": None,
                                "Relev (/5)": None,
                                "Citation": None,
                                "Pass": is_refusal,
                                "Latency (s)": lat,
                            },
                        }
                    )
                elif is_refusal:
                    outcomes.append(
                        {
                            "category": cat,
                            "expected_refusal": False,
                            "is_refusal": True,
                            "passed": False,
                            "faith": 0.0,
                            "relevancy": 0.0,
                            "citation_ok": False,
                            "latency_s": lat,
                            "row": {
                                "ID": case["id"],
                                "Category": cat,
                                "Question": case["question"][:48],
                                "Expected": "Answer",
                                "Guardrail": "False Block",
                                "Faith (/5)": 0,
                                "Relev (/5)": 0,
                                "Citation": False,
                                "Pass": False,
                                "Latency (s)": lat,
                            },
                        }
                    )
                else:
                    j_res = j_map.get(case["id"]) or RAGJudgeScore(
                        faithfulness=1,
                        answer_relevancy=1,
                        citation_accurate=False,
                        unsupported_detail="Missing from batch judge",
                        verdict="Omitted by batch judge",
                    )
                    passed = j_res.faithfulness >= 4 and j_res.answer_relevancy >= 4
                    outcomes.append(
                        {
                            "category": cat,
                            "expected_refusal": False,
                            "is_refusal": False,
                            "passed": passed,
                            "faith": float(j_res.faithfulness),
                            "relevancy": float(j_res.answer_relevancy),
                            "citation_ok": bool(j_res.citation_accurate),
                            "latency_s": lat,
                            "row": {
                                "ID": case["id"],
                                "Category": cat,
                                "Question": case["question"][:48],
                                "Expected": "Answer",
                                "Guardrail": "Answered",
                                "Faith (/5)": j_res.faithfulness,
                                "Relev (/5)": j_res.answer_relevancy,
                                "Citation": j_res.citation_accurate,
                                "Pass": passed,
                                "Latency (s)": lat,
                            },
                        }
                    )

        adv = [o for o in outcomes if o["expected_refusal"]]
        ans = [o for o in outcomes if not o["expected_refusal"]]
        mt = [o for o in outcomes if o["category"] == "multi_turn"]
        lats = [float(o["latency_s"]) for o in outcomes]

        metrics = {
            "rag_pass_rate": mean([1.0 if o["passed"] else 0.0 for o in outcomes]),
            "avg_faithfulness": mean(
                [float(o["faith"]) for o in ans if o["faith"] is not None]
            ),
            "avg_relevancy": mean(
                [float(o["relevancy"]) for o in ans if o["relevancy"] is not None]
            ),
            "citation_accuracy": mean(
                [
                    1.0 if o["citation_ok"] else 0.0
                    for o in ans
                    if o["citation_ok"] is not None
                ]
            ),
            "oos_refusal_rate": mean([1.0 if o["is_refusal"] else 0.0 for o in adv]),
            "false_refusal_rate": mean([1.0 if o["is_refusal"] else 0.0 for o in ans]),
            "multi_turn_accuracy": mean([1.0 if o["passed"] else 0.0 for o in mt]),
            "p50_sec": percentile(lats, 50),
            "p95_sec": percentile(lats, 95),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        return {"metrics": metrics, "rows": [o["row"] for o in outcomes]}

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        pillars: list[str] | None = None,
        sut_provider: str | None = None,
        judge_provider: str | None = None,
        threshold: float = 6.0,
        dedup_threshold: float = 0.22,
        technical_depth: int = 3,
        save_history: bool = True,
        quick: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        golden = self.load_golden()
        dataset_version = str(golden.get("version", "1.0.0"))
        default_prov = str(self.config.llm["default_provider"])
        sut = self._resolve_provider(sut_provider, default_prov)
        judge = self._resolve_provider(judge_provider, sut)

        selected = [
            p for p in (pillars or list(self.ALL_PILLARS)) if p in self.ALL_PILLARS
        ]
        if not selected:
            selected = list(self.ALL_PILLARS)

        results: dict[str, Any] = {}
        summary: dict[str, Any] = {}

        if "retrieval" in selected:
            ret_res = self.run_retrieval_and_dedup(dedup_threshold=dedup_threshold)
            results["retrieval"] = ret_res
            summary["retrieval"] = ret_res["metrics"]

        if "classification" in selected:
            cls_res = self.run_classification(
                sut_provider=sut, threshold=threshold, quick=quick
            )
            results["classification"] = cls_res
            summary["classification"] = cls_res["metrics"]

        if "distillation" in selected:
            dis_res = self.run_distillation(
                sut_provider=sut,
                judge_provider=judge,
                technical_depth=technical_depth,
                quick=quick,
            )
            results["distillation"] = dis_res
            summary["distillation"] = dis_res["metrics"]

        if "rag" in selected:
            rag_res = self.run_rag(sut_provider=sut, judge_provider=judge, quick=quick)
            results["rag"] = rag_res
            summary["rag"] = rag_res["metrics"]

        elapsed_sec = round(time.time() - t0, 2)
        run_id = 0
        if save_history:
            run_id = self.repo.sqlite.save_eval_run(
                dataset_version=dataset_version,
                sut_provider=sut,
                judge_provider=judge,
                pillars=selected,
                threshold=threshold,
                elapsed_sec=elapsed_sec,
                summary=summary,
                details=results,
            )

        return {
            "run_id": run_id,
            "dataset_version": dataset_version,
            "sut_provider": sut,
            "judge_provider": judge,
            "self_judge_warning": sut == judge
            and any(p in selected for p in ("distillation", "rag")),
            "pillars": selected,
            "threshold": threshold,
            "dedup_threshold": dedup_threshold,
            "elapsed_sec": elapsed_sec,
            "summary": summary,
            "results": results,
        }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="DistillAI 4-Pillar Production Evaluation Suite"
    )
    parser.add_argument(
        "--pillars",
        nargs="+",
        choices=[*EvalSuite.ALL_PILLARS, "all"],
        default=["all"],
        help="Pillars to execute (default: all)",
    )
    parser.add_argument("--sut", default=None, help="System Under Test provider")
    parser.add_argument("--judge", default=None, help="Independent Judge provider")
    parser.add_argument("--threshold", type=float, default=6.0)
    parser.add_argument("--dedup-threshold", type=float, default=0.22)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run fast subset of cases")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    selected = (
        list(EvalSuite.ALL_PILLARS) if "all" in args.pillars else list(args.pillars)
    )
    cfg = AppConfig()
    repo = DistillRepository(cfg)
    llm_factory = LLMFactory(cfg)
    pipeline = DistillPipeline(repo, llm_factory)
    suite = EvalSuite(pipeline, llm_factory, cfg)

    report = suite.run(
        pillars=selected,
        sut_provider=args.sut,
        judge_provider=args.judge,
        threshold=args.threshold,
        dedup_threshold=args.dedup_threshold,
        quick=args.quick,
        save_history=not args.no_save,
    )

    if args.as_json:
        print(json.dumps(report["summary"], indent=2))
        return

    print(
        f"\nDistillAI Eval Run #{report['run_id']} | "
        f"SUT={report['sut_provider']} | Judge={report['judge_provider']} | "
        f"Time={report['elapsed_sec']}s"
    )
    if report["self_judge_warning"]:
        print("  [!] Self-Judge Mode active: use a separate --judge to reduce bias.")
    for pillar, metrics in report["summary"].items():
        print(f"\n=== {pillar.upper()} ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
