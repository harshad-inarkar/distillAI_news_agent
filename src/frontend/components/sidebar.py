import time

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


def render_sidebar(services, cfg: dict) -> str:
    with st.sidebar:
        st.title("⚡ DistillAI")
        st.caption("Autonomous AI Signal & News Agent")

        prov_opts = services.llm.get_dynamic_providers()
        prov_keys = [p[0] for p in prov_opts]
        prov_labels = {p[0]: p[1] for p in prov_opts}
        cur_idx = (
            prov_keys.index(cfg["provider"]) if cfg["provider"] in prov_keys else 0
        )
        provider = st.selectbox(
            "Model Provider",
            prov_keys,
            index=cur_idx,
            format_func=lambda k: prov_labels[k],
        )

        with st.expander("🎛️ Feed Tuning Sliders", expanded=True):
            min_score = st.slider(
                "Signal Score Threshold", 5.0, 9.5, float(cfg["min_score"]), 0.5
            )
            technical_depth = st.slider(
                "Technical Depth (1=Exec, 5=Research)",
                1,
                5,
                int(cfg["technical_depth"]),
            )
            novelty_bias = st.slider(
                "Novelty vs. Popularity Bias",
                0.0,
                1.0,
                float(cfg.get("novelty_bias", 0.65)),
                0.05,
            )
            trust_weight = st.slider(
                "Source Trust Weight", 0.0, 1.0, float(cfg["trust_weight"]), 0.05
            )
            dedup_threshold = st.slider(
                "Dedup Strictness (lower=stricter)",
                0.10,
                0.45,
                float(cfg["dedup_threshold"]),
                0.02,
            )
            max_per_source = st.slider(
                "Max Raw Items / Source", 1, 8, int(cfg["max_per_source"])
            )
            skip_self_eval = st.toggle(
                "⚡ Fast Sync (Skip Self-Eval Loop)", value=bool(cfg["skip_self_eval"])
            )

        updates = {
            "provider": provider,
            "min_score": min_score,
            "technical_depth": technical_depth,
            "novelty_bias": novelty_bias,
            "trust_weight": trust_weight,
            "dedup_threshold": dedup_threshold,
            "max_per_source": max_per_source,
            "skip_self_eval": skip_self_eval,
        }
        if any(cfg.get(k) != v for k, v in updates.items()):
            cfg.update(updates)
            services.repo.sqlite.save_user_settings(cfg)

        if st.button("🔄 Run Agent Sync", type="primary", use_container_width=True):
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
                results = services.pipeline.run_batch(
                    chunk, max_concurrency=concurrency
                )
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

            elapsed = round(time.time() - t0, 1)
            status.empty()
            if failed:
                st.warning(
                    f"Scanned {len(raw_items)} in {elapsed}s → Kept {kept} · Failed {failed}"
                )
            else:
                st.success(
                    f"Scanned {len(raw_items)} in {elapsed}s → Kept {kept} high-signal items."
                )

        persona_rules = services.repo.sqlite.get_persona_rules()
        rule_cnt = (
            len([ln for ln in persona_rules.splitlines() if ln.strip()])
            if persona_rules
            else 0
        )
        st.divider()
        st.caption(
            f"🧠 **Semantic Persona:** `{rule_cnt} active rules` *(edit in Settings)*"
        )
        if st.session_state.get("last_fetch_report"):
            with st.expander("📋 Last Sync Report", expanded=False):
                for sname, stat in st.session_state.last_fetch_report.items():
                    icon = "✅" if stat.startswith("OK") else "⚠️"
                    st.caption(f"{icon} **{sname}**: {stat}")

    return provider
