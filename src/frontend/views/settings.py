import pandas as pd
import streamlit as st


def render_settings_view(services, cfg: dict, provider: str):
    st.markdown(
        """
        <div class="distill-header">
            <div>
                <h2 class="distill-title">Settings</h2>
                <div class="distill-subtitle">Configure LLM provider, ingestion tuning, keyword filters, ranking weights, persona, and evaluations.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sub_model, sub_prefs, sub_rank, sub_persona, sub_evals = st.tabs(
        [
            "🎛️ Model & Tuning",
            "🎯 Topics & Keywords",
            "⚖️ Ranking Weights",
            "🧠 Semantic Persona",
            "🧪 Evals",
        ]
    )

    with sub_model:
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

        st.divider()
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
            "⚡ Fast Sync (Skip Self-Eval Loop)", value=bool(cfg["skip_self_eval"])
        )

        if st.button("💾 Save Model & Tuning", type="primary"):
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
            st.success("Model provider & tuning sliders saved!")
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
            "⚡ Boost Keywords (comma-separated)", value=cfg.get("boost_keywords", "")
        )
        block_kw = col_k2.text_area(
            "🚫 Block Keywords (comma-separated)", value=cfg.get("block_keywords", "")
        )

        if st.button("💾 Save Topics & Keywords", type="primary"):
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
            st.success("Topics & keyword rules saved! Feeds re-ranked immediately.")

    with sub_rank:
        st.subheader("Ranking Weights")
        st.caption(
            "Controls how DistillAI orders items within your selected timeline (applies live to Feeds & Topics)."
        )
        c_w1, c_w2 = st.columns(2)
        w_virality = c_w1.slider(
            "🔥 Virality Weight", 0.0, 1.0, float(cfg["w_virality"]), 0.05
        )
        w_recency = c_w2.slider(
            "⏱️ Recency Weight", 0.0, 1.0, float(cfg["w_recency"]), 0.05
        )
        w_research = c_w1.slider(
            "🔬 Research Depth Weight", 0.0, 1.0, float(cfg["w_research_depth"]), 0.05
        )
        w_community = c_w2.slider(
            "👥 Community Traction (Upvotes/Stars/Downloads)",
            0.0,
            1.0,
            float(cfg["w_community"]),
            0.05,
        )

        if st.button("💾 Save Ranking Weights", type="primary"):
            cfg.update(
                {
                    "w_virality": w_virality,
                    "w_recency": w_recency,
                    "w_research_depth": w_research,
                    "w_community": w_community,
                }
            )
            services.repo.sqlite.save_user_settings(cfg)
            st.success("Ranking weights saved!")

    with sub_persona:
        st.subheader("Auto-Updating Semantic Persona Profile")
        st.caption(
            "Synthesized every 5 new 👍/👎 votes and injected into System-1 grading and System-2 distillation."
        )
        edited_rules = st.text_area(
            "Current Persona Rules (editable)",
            value=services.repo.sqlite.get_persona_rules(),
            height=180,
        )
        col_p1, col_p2 = st.columns(2)
        if col_p1.button("💾 Save Edited Rules"):
            services.repo.sqlite.save_persona_rules(edited_rules)
            st.success("Persona rules saved!")
        if col_p2.button("✨ Regenerate Persona from Recent Votes", type="primary"):
            with st.spinner("Synthesizing preference rules..."):
                services.pipeline.refresh_persona_profile(provider=provider)
            st.success("Persona Profile refreshed!")
            st.rerun()

    with sub_evals:
        st.subheader("Synthetic Dataset & LLM-as-a-Judge Evaluation")
        use_cache = st.checkbox(
            "Reuse cached data/synthetic_eval_dataset.json (faster)", value=True
        )
        if st.button("▶️ Run Eval Suite", type="primary"):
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
