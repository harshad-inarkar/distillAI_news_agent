import time

import pandas as pd
import streamlit as st


def _build_runtime_settings(c: dict) -> dict:
    no_filter = c["filter_mode"] == "No Filters (All AI Signal)"
    if c["filter_mode"] == "Curated Topics":
        topics_prompt = ", ".join(c.get("curated_topics", [])) or "General AI"
    elif c["filter_mode"] == "Open-Ended Prompt":
        topics_prompt = c.get("open_ended_prompt", "")
    else:
        topics_prompt = ""
    return {
        "provider": c["provider"],
        "no_filter": no_filter,
        "topics_prompt": topics_prompt,
        "boost_keywords": c.get("boost_keywords", ""),
        "block_keywords": c.get("block_keywords", ""),
        "min_score": c["min_score"],
        "technical_depth": c["technical_depth"],
        "novelty_bias": c.get("novelty_bias", 0.65),
        "trust_weight": c["trust_weight"],
        "dedup_threshold": c["dedup_threshold"],
        "skip_self_eval": c["skip_self_eval"],
    }


def _run_agent_sync(services, cfg: dict, provider: str) -> None:
    t0 = time.time()
    status = st.empty()
    status.info("Fetching active platforms in parallel...")
    raw_items, report = services.ingestor.fetch_all(
        max_per_source=cfg["max_per_source"],
        block_keywords=cfg.get("block_keywords", ""),
    )
    st.session_state.last_fetch_report = report

    runtime_settings = _build_runtime_settings(cfg)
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
        else int(services.config.agent["batch_concurrency"])
    )
    progress = st.progress(0.0)
    kept = failed = done = 0

    for i in range(0, len(inputs), concurrency):
        chunk = inputs[i : i + concurrency]
        status.info(
            f"Processing {i + 1}-{min(i + concurrency, len(inputs))} / {len(inputs)}..."
        )
        results = services.pipeline.run_batch(chunk, max_concurrency=concurrency)
        for out in results:
            if isinstance(out, Exception):
                failed += 1
                print(f"[Sync Error] {out}", flush=True)
            elif (
                isinstance(out, dict)
                and not out["is_duplicate"]
                and out["relevance_score"] >= cfg["min_score"]
            ):
                kept += 1
        done += len(chunk)
        progress.progress(done / max(1, len(inputs)))
        if provider == "openrouter":
            time.sleep(3.1)

    services.repo.sqlite.set_last_sync_at()
    elapsed = round(time.time() - t0, 1)
    status.empty()
    if failed:
        st.warning(
            f"Scanned {len(raw_items)} in {elapsed}s → Kept {kept} · Failed {failed}"
        )
    else:
        st.success(
            f"Synced {kept} high-signal items from {len(raw_items)} scanned in {elapsed}s."
        )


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
            c_s1.markdown("#### Agent Sync")
            c_s1.caption(
                "Fetch enabled platforms, grade relevance, distill summaries, and update ChromaDB."
            )
            if c_s2.button(
                "Run Agent Sync",
                icon=":material/sync:",
                type="primary",
                use_container_width=True,
            ):
                _run_agent_sync(services, cfg, provider)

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
            "Max Raw Items / Source", 1, 8, int(cfg["max_per_source"])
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
        st.subheader("Synthetic Dataset & LLM-as-a-Judge Evaluation")
        use_cache = st.checkbox(
            "Reuse cached data/synthetic_eval_dataset.json (faster)", value=True
        )
        if st.button("Run Eval Suite", icon=":material/play_arrow:", type="primary"):
            with st.spinner("Running Grader + Distiller + Judge..."):
                res = services.eval_suite.run(
                    provider=provider, threshold=cfg["min_score"], use_cache=use_cache
                )
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Precision", f"{res['precision'] * 100:.0f}%")
            m2.metric("Recall", f"{res['recall'] * 100:.0f}%")
            m3.metric("F1 Score", f"{res['f1'] * 100:.0f}%")
            m4.metric("Faithfulness", f"{res['avg_faithfulness']}/5")
            m5.metric("Signal Density", f"{res['avg_signal_density']}/5")
            m6.metric("Runtime", f"{res['elapsed_sec']}s")
            st.dataframe(pd.DataFrame(res["rows"]), use_container_width=True)
