import pandas as pd
import streamlit as st


def render_settings_view(services, cfg: dict, provider: str):
    sub_prefs, sub_rank, sub_persona, sub_evals = st.tabs(
        [
            "🎯 Topics & Keywords",
            "⚖️ Ranking Weights",
            "🧠 Semantic Persona",
            "🧪 LLM-as-a-Judge Evals",
        ]
    )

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
