import time

import streamlit as st

NAV_ITEMS = [
    ("Feed", "🔥  Feed"),
    ("Ask DistillAI", "✨  Ask DistillAI"),
    ("Topics", "🗂️  Topics"),
    ("Sources", "📡  Sources"),
    ("Settings", "⚙️  Settings"),
]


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
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Feed"

    provider = cfg["provider"]

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.2rem 0 0.8rem 0;">
                <div style="font-size:1.35rem;font-weight:700;color:#E6EDF3;letter-spacing:-0.02em;">
                    ⚡ Distill<span style="color:#2DD4BF;">AI</span>
                </div>
                <div style="font-size:0.78rem;color:#8B949E;margin-top:2px;">
                    Autonomous AI Signal Agent
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Vertical navigation
        for page_key, label in NAV_ITEMS:
            is_active = st.session_state.active_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = page_key
                st.rerun()

        st.divider()

        if st.button(
            "🔄  Run Agent Sync",
            key="sidebar_sync_btn",
            use_container_width=True,
        ):
            t0 = time.time()
            status = st.empty()
            status.info("Fetching active platforms...")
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
                st.success(f"Synced {kept}/{len(raw_items)} signals in {elapsed}s.")

        # Compact system footer
        persona_rules = services.repo.sqlite.get_persona_rules()
        rule_cnt = (
            len([ln for ln in persona_rules.splitlines() if ln.strip()])
            if persona_rules
            else 0
        )
        st.caption(
            f"Provider: `{provider}`\n\n"
            f"Threshold: `{cfg['min_score']}/10` · Persona: `{rule_cnt} rules`"
        )

        if st.session_state.get("last_fetch_report"):
            with st.expander("Last Sync Report", expanded=False):
                for sname, stat in st.session_state.last_fetch_report.items():
                    icon = "✅" if stat.startswith("OK") else "⚠️"
                    st.caption(f"{icon} **{sname}**: {stat}")

    return st.session_state.active_page
