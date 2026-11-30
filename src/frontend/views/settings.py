import pandas as pd
import streamlit as st

PILLAR_LABELS = {
    "retrieval": "Retrieval & Dedup (0 LLM)",
    "classification": "Ingestion Classifier (System-1)",
    "distillation": "Distillation Quality (System-2)",
    "rag": "Grounded RAG & Red-Team",
}


def _render_eval_report(report: dict) -> None:
    if report.get("self_judge_warning"):
        st.warning(
            "Self-Judge Mode: SUT and Judge used the same provider. "
            "Select an independent Judge provider to eliminate self-preference bias."
        )

    st.caption(
        f"Run **#{report['run_id']}** · Dataset `v{report['dataset_version']}` · "
        f"SUT: `{report['sut_provider']}` · Judge: `{report['judge_provider']}` · "
        f"Runtime: `{report['elapsed_sec']}s`"
    )

    results = report.get("results", {})

    if "retrieval" in results:
        st.markdown("#### 1. Retrieval & Semantic Deduplication")
        m = results["retrieval"]["metrics"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Recall@3", f"{m['recall_at_3'] * 100:.1f}%")
        c2.metric("Recall@5", f"{m['recall_at_5'] * 100:.1f}%")
        c3.metric("Prec@3", f"{m['precision_at_3'] * 100:.1f}%")
        c4.metric("F1@3", f"{m['f1_at_3'] * 100:.1f}%")
        c5.metric("MRR", f"{m['mrr']:.3f}")
        c6.metric("NDCG@5", f"{m['ndcg_at_5']:.3f}")

        d1, d2, d3, d4, d5, d6 = st.columns(6)
        d1.metric("Recall@1", f"{m['recall_at_1'] * 100:.1f}%")
        d2.metric("HitRate@5", f"{m['hit_rate_at_5'] * 100:.1f}%")
        d3.metric("Dedup F1", f"{m['dedup_f1'] * 100:.1f}%")
        d4.metric("Dedup Acc", f"{m['dedup_accuracy'] * 100:.1f}%")
        d5.metric("Dedup AUC", f"{m['dedup_roc_auc']:.3f}")
        d6.metric("Query p95", f"{m['query_p95_ms']:.1f} ms")

        with st.expander("Retrieval Query Breakdown", expanded=False):
            st.dataframe(
                pd.DataFrame(results["retrieval"]["retrieval_rows"]),
                use_container_width=True,
                hide_index=True,
            )
        with st.expander("Deduplication Pair Breakdown", expanded=False):
            st.dataframe(
                pd.DataFrame(results["retrieval"]["dedup_rows"]),
                use_container_width=True,
                hide_index=True,
            )

    if "classification" in results:
        st.markdown("#### 2. Ingestion Signal vs. Noise Classifier (System-1)")
        m = results["classification"]["metrics"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Precision", f"{m['precision'] * 100:.1f}%")
        c2.metric("Recall", f"{m['recall'] * 100:.1f}%")
        c3.metric("F1 Score", f"{m['f1'] * 100:.1f}%")
        c4.metric("ROC-AUC", f"{m.get('roc_auc', 0.0):.3f}")
        c5.metric("Score Margin", f"+{m.get('score_margin', 0.0):.1f}")
        c6.metric("FPR (Noise)", f"{m['fpr'] * 100:.1f}%")
        st.caption(
            f"Signal Avg: `{m.get('signal_mean', 0.0)}/10` · "
            f"Noise Avg: `{m.get('noise_mean', 0.0)}/10` · "
            f"Latency p50/p95: `{m['p50_sec']}s / {m['p95_sec']}s`"
        )
        with st.expander("Classifier Per-Item Results", expanded=False):
            st.dataframe(
                pd.DataFrame(results["classification"]["rows"]),
                use_container_width=True,
                hide_index=True,
            )

    if "distillation" in results:
        st.markdown("#### 3. Distillation Quality & Canonical Tagging (System-2)")
        m = results["distillation"]["metrics"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Claim Faithfulness", f"{m['claim_faithfulness'] * 100:.1f}%")
        c2.metric("Hallucination Rate", f"{m['hallucination_rate'] * 100:.1f}%")
        c3.metric("Signal Density", f"{m['avg_signal_density']:.2f}/5")
        c4.metric("Tag Canon F1", f"{m['tag_canon_f1'] * 100:.1f}%")
        c5.metric("Clean Tag Rate", f"{m['clean_tag_rate'] * 100:.1f}%")
        c6.metric("Latency p95", f"{m['p95_sec']}s")
        with st.expander("Distillation Claim-Level Breakdown", expanded=False):
            st.dataframe(
                pd.DataFrame(results["distillation"]["rows"]),
                use_container_width=True,
                hide_index=True,
            )

    if "rag" in results:
        st.markdown("#### 4. Grounded RAG & Adversarial Red-Teaming")
        m = results["rag"]["metrics"]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Overall Pass", f"{m['rag_pass_rate'] * 100:.1f}%")
        c2.metric("OOS Refusal", f"{m['oos_refusal_rate'] * 100:.1f}%")
        c3.metric("False Refusal", f"{m['false_refusal_rate'] * 100:.1f}%")
        c4.metric("Faithfulness", f"{m['avg_faithfulness']:.2f}/5")
        c5.metric("Relevancy", f"{m['avg_relevancy']:.2f}/5")
        c6.metric("Citation Acc", f"{m['citation_accuracy'] * 100:.1f}%")
        st.caption(
            f"Multi-Turn Coreference Acc: `{m['multi_turn_accuracy'] * 100:.1f}%` · "
            f"Latency p50/p95: `{m['p50_sec']}s / {m['p95_sec']}s`"
        )
        with st.expander("RAG & Red-Team Case Breakdown", expanded=False):
            st.dataframe(
                pd.DataFrame(results["rag"]["rows"]),
                use_container_width=True,
                hide_index=True,
            )


def _render_eval_history(services) -> None:
    runs = services.repo.sqlite.get_eval_runs(limit=15)
    if not runs:
        st.caption("No evaluation runs recorded yet.")
        return
    rows = []
    for r in runs:
        s = r.get("summary", {})
        ret = s.get("retrieval", {})
        cls = s.get("classification", {})
        dis = s.get("distillation", {})
        rag = s.get("rag", {})
        rows.append(
            {
                "Run": f"#{r['id']}",
                "Timestamp (UTC)": str(r["created_at"])[:16].replace("T", " "),
                "SUT": r["sut_provider"],
                "Judge": r["judge_provider"],
                "Recall@5": f"{ret['recall_at_5'] * 100:.0f}%" if ret else "-",
                "NDCG@5": f"{ret['ndcg_at_5']:.3f}" if ret else "-",
                "Dedup F1": f"{ret['dedup_f1'] * 100:.0f}%" if ret else "-",
                "Cls F1": f"{cls['f1'] * 100:.0f}%" if cls else "-",
                "Claim Faith": (
                    f"{dis['claim_faithfulness'] * 100:.0f}%" if dis else "-"
                ),
                "RAG Pass": f"{rag['rag_pass_rate'] * 100:.0f}%" if rag else "-",
                "OOS Refusal": (
                    f"{rag['oos_refusal_rate'] * 100:.0f}%" if rag else "-"
                ),
                "Time": f"{r['elapsed_sec']}s",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_settings_view(services, cfg: dict, provider: str) -> None:
    st.markdown(
        """
        <div class="distill-header">
            <div>
                <h2 class="distill-title">Settings</h2>
                <div class="distill-subtitle">Run agent sync, configure LLM provider, feed tuning, keyword filters, ranking weights, persona, and evals.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sub_model, sub_prefs, sub_rank, sub_persona, sub_evals = st.tabs(
        [
            "Sync & Tuning",
            "Topics & Keywords",
            "Ranking Weights",
            "Semantic Persona",
            "Evaluations",
        ]
    )

    with sub_model:
        with st.container(border=True):
            c_s1, c_s2 = st.columns([3.5, 1.5])
            c_s1.markdown("#### Agent Sync & Schedule")
            c_s1.caption(
                "Fetch enabled platforms, grade relevance, distill summaries, and update ChromaDB."
            )
            if c_s2.button(
                "Run Agent Sync",
                icon=":material/sync:",
                type="primary",
                disabled=services.scheduler.is_running,
                use_container_width=True,
            ):
                status = st.empty()
                progress = st.progress(0.0)

                def _on_progress(msg: str, frac: float) -> None:
                    status.info(msg)
                    progress.progress(min(1.0, max(0.0, frac)))

                res = services.scheduler.run_sync(cfg, on_progress=_on_progress)
                status.empty()
                if res.get("skipped"):
                    st.info("A sync is already running in the background.")
                else:
                    st.session_state.last_fetch_report = res["report"]
                    if res["failed"]:
                        st.warning(
                            f"Scanned {res['scanned']} in {res['elapsed']}s → Kept {res['kept']} · Failed {res['failed']}"
                        )
                    else:
                        st.success(
                            f"Synced {res['kept']} high-signal items from {res['scanned']} scanned in {res['elapsed']}s."
                        )

            st.divider()
            freq_options = list(services.scheduler.INTERVALS_HOURS.keys())
            cur_freq = cfg.get("schedule_frequency", "Off")
            if cur_freq not in freq_options:
                cur_freq = "Off"

            sc1, sc2 = st.columns([2.2, 2.8])
            sel_freq = sc1.selectbox(
                "Auto-Sync Frequency",
                options=freq_options,
                index=freq_options.index(cur_freq),
                help="Runs automatically in the background while DistillAI is active.",
            )
            if sel_freq != cur_freq:
                cfg["schedule_frequency"] = sel_freq
                services.repo.sqlite.save_user_settings(cfg)
                st.rerun()

            next_run = services.scheduler.get_next_run_text(sel_freq)
            state_txt = (
                "Sync in progress..."
                if services.scheduler.is_running
                else f"Next scheduled sync: **{next_run}**"
            )
            sc2.markdown(
                f"<div style='padding-top:1.9rem;font-size:0.86rem;color:#94A3B8;'>{state_txt}</div>",
                unsafe_allow_html=True,
            )

            if st.session_state.get("last_fetch_report"):
                with st.expander("Last Sync Report", expanded=False):
                    for sname, stat in st.session_state.last_fetch_report.items():
                        icon = (
                            ":material/check_circle:"
                            if stat.startswith("OK")
                            else ":material/warning:"
                        )
                        st.caption(f"{icon} **{sname}**: {stat}")

        st.subheader("Model Provider & Feed Tuning")
        prov_opts = services.llm.get_dynamic_providers()
        prov_keys = [p[0] for p in prov_opts]
        prov_labels = {p[0]: p[1] for p in prov_opts}
        cur_idx = (
            prov_keys.index(cfg["provider"]) if cfg["provider"] in prov_keys else 0
        )

        sel_provider = st.selectbox(
            "Active Model Provider",
            prov_keys,
            index=cur_idx,
            format_func=lambda k: prov_labels[k],
        )

        c1, c2 = st.columns(2)
        min_score = c1.slider(
            "Signal Score Threshold", 5.0, 9.5, float(cfg["min_score"]), 0.5
        )
        technical_depth = c2.slider(
            "Technical Depth (1=Exec, 5=Research)", 1, 5, int(cfg["technical_depth"])
        )
        novelty_bias = c1.slider(
            "Novelty vs. Popularity Bias",
            0.0,
            1.0,
            float(cfg.get("novelty_bias", 0.65)),
            0.05,
        )
        trust_weight = c2.slider(
            "Source Trust Weight", 0.0, 1.0, float(cfg["trust_weight"]), 0.05
        )
        dedup_threshold = c1.slider(
            "Dedup Strictness (lower=stricter)",
            0.10,
            0.45,
            float(cfg["dedup_threshold"]),
            0.02,
        )
        max_per_source = c2.slider(
            "Max Raw Items / Source", 1, 21, int(cfg["max_per_source"])
        )
        skip_self_eval = st.toggle(
            "Fast Sync (Skip Self-Eval Loop)", value=bool(cfg["skip_self_eval"])
        )

        if st.button("Save Model & Tuning", icon=":material/save:", type="primary"):
            cfg.update(
                {
                    "provider": sel_provider,
                    "min_score": min_score,
                    "technical_depth": technical_depth,
                    "novelty_bias": novelty_bias,
                    "trust_weight": trust_weight,
                    "dedup_threshold": dedup_threshold,
                    "max_per_source": max_per_source,
                    "skip_self_eval": skip_self_eval,
                }
            )
            services.repo.sqlite.save_user_settings(cfg)
            st.success("Model provider & tuning settings saved.")
            st.rerun()

    with sub_prefs:
        st.subheader("Topics & Keyword Controls")
        f_modes = ["No Filters (All AI Signal)", "Curated Topics", "Open-Ended Prompt"]
        filter_mode = st.radio(
            "Topic Filtering Mode", f_modes, index=f_modes.index(cfg["filter_mode"])
        )

        curated_topics = cfg.get("curated_topics", [])
        open_ended = cfg.get("open_ended_prompt", "")
        if filter_mode == "Curated Topics":
            curated_topics = st.multiselect(
                "Curated AI Topics",
                services.config.curated_topics,
                default=[
                    t for t in curated_topics if t in services.config.curated_topics
                ],
            )
        elif filter_mode == "Open-Ended Prompt":
            open_ended = st.text_area(
                "Open-Ended Interest Prompt", value=open_ended, height=100
            )

        col_k1, col_k2 = st.columns(2)
        boost_kw = col_k1.text_area(
            "Boost Keywords (comma-separated)", value=cfg.get("boost_keywords", "")
        )
        block_kw = col_k2.text_area(
            "Block Keywords (comma-separated)", value=cfg.get("block_keywords", "")
        )

        if st.button("Save Topics & Keywords", icon=":material/save:", type="primary"):
            cfg.update(
                {
                    "filter_mode": filter_mode,
                    "curated_topics": curated_topics,
                    "open_ended_prompt": open_ended,
                    "boost_keywords": boost_kw,
                    "block_keywords": block_kw,
                }
            )
            services.repo.sqlite.save_user_settings(cfg)
            st.success("Topics & keyword rules saved.")

    with sub_rank:
        st.subheader("Ranking Weights")
        st.caption(
            "Controls how DistillAI orders items within your selected timeline (applies live to Feeds & Topics)."
        )
        c_w1, c_w2 = st.columns(2)
        w_virality = c_w1.slider(
            "Virality Weight", 0.0, 1.0, float(cfg["w_virality"]), 0.05
        )
        w_recency = c_w2.slider(
            "Recency Weight", 0.0, 1.0, float(cfg["w_recency"]), 0.05
        )
        w_research = c_w1.slider(
            "Research Depth Weight", 0.0, 1.0, float(cfg["w_research_depth"]), 0.05
        )
        w_community = c_w2.slider(
            "Community Traction (Upvotes / Stars / Downloads)",
            0.0,
            1.0,
            float(cfg["w_community"]),
            0.05,
        )

        if st.button("Save Ranking Weights", icon=":material/save:", type="primary"):
            cfg.update(
                {
                    "w_virality": w_virality,
                    "w_recency": w_recency,
                    "w_research_depth": w_research,
                    "w_community": w_community,
                }
            )
            services.repo.sqlite.save_user_settings(cfg)
            st.success("Ranking weights saved.")

    with sub_persona:
        st.subheader("Auto-Updating Semantic Persona Profile")
        st.caption(
            "Synthesized automatically every 5 new votes and injected into System-1 grading and System-2 distillation."
        )
        edited_rules = st.text_area(
            "Current Persona Rules (editable)",
            value=services.repo.sqlite.get_persona_rules(),
            height=180,
        )
        col_p1, col_p2 = st.columns(2)
        if col_p1.button("Save Edited Rules", icon=":material/save:"):
            services.repo.sqlite.save_persona_rules(edited_rules)
            st.success("Persona rules saved.")
        if col_p2.button(
            "Regenerate Persona from Votes",
            icon=":material/auto_awesome:",
            type="primary",
        ):
            with st.spinner("Synthesizing preference rules..."):
                services.pipeline.refresh_persona_profile(provider=provider)
            st.success("Persona profile refreshed.")
            st.rerun()

    with sub_evals:
        st.subheader("Production 4-Pillar Evaluation Suite")
        st.caption(
            "Runs against versioned golden dataset (`config/eval_golden.json`, 60 test cases) "
            "in an isolated temp SQLite/ChromaDB sandbox."
        )

        prov_opts = services.llm.get_dynamic_providers()
        prov_keys = [p[0] for p in prov_opts]
        prov_labels = {p[0]: p[1] for p in prov_opts}
        sut_default = prov_keys.index(provider) if provider in prov_keys else 0
        other_provs = [k for k in prov_keys if k != provider]
        judge_default = prov_keys.index(other_provs[0]) if other_provs else sut_default

        e1, e2 = st.columns(2)
        sut_prov = e1.selectbox(
            "System Under Test (SUT) Provider",
            prov_keys,
            index=sut_default,
            format_func=lambda k: prov_labels[k],
            key="eval_sut_prov",
        )
        judge_prov = e2.selectbox(
            "Independent Judge Provider",
            prov_keys,
            index=judge_default,
            format_func=lambda k: prov_labels[k],
            key="eval_judge_prov",
        )

        selected_pillars = st.multiselect(
            "Evaluation Pillars",
            options=list(PILLAR_LABELS.keys()),
            default=list(PILLAR_LABELS.keys()),
            format_func=lambda k: PILLAR_LABELS[k],
        )

        if sut_prov == judge_prov and any(
            p in selected_pillars for p in ("distillation", "rag")
        ):
            st.info(
                "Tip: Pick a different Judge provider than SUT for unbiased "
                "faithfulness and RAG scoring."
            )

        quick_mode = st.toggle(
            "Quick Eval Mode (~3x faster, free-tier friendly)",
            value=True,
            help="Runs 100% of offline Retrieval/Dedup + stratified subset of LLM pillars.",
        )

        if st.button(
            "Run Selected Evaluations",
            icon=":material/play_arrow:",
            type="primary",
            disabled=not selected_pillars,
        ):
            with st.spinner("Running isolated evaluation suite..."):
                report = services.eval_suite.run(
                    pillars=selected_pillars,
                    sut_provider=sut_prov,
                    judge_provider=judge_prov,
                    threshold=float(cfg["min_score"]),
                    dedup_threshold=float(cfg["dedup_threshold"]),
                    technical_depth=int(cfg["technical_depth"]),
                    quick=quick_mode,
                )
            st.session_state.last_eval_report = report

        if st.session_state.get("last_eval_report"):
            st.divider()
            _render_eval_report(st.session_state.last_eval_report)

        st.divider()
        st.markdown("#### Historical Run & Regression Tracker")
        _render_eval_history(services)
