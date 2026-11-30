import streamlit as st

from frontend.components.cards import render_item_card


def render_feeds_view(services, cfg: dict, provider: str):
    st.markdown(
        """
        <div class="distill-header">
            <div>
                <h2 class="distill-title">Signal Feed</h2>
                <div class="distill-subtitle">High-signal AI papers, releases, repos, and sovereign AI updates ranked for your persona.</div>
            </div>
            <span class="teal-pill">LIVE RANKING</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    timelines = list(services.config.timeline_days.keys())
    c_time, c_type = st.columns([4, 1.6])
    timeline = (
        c_time.segmented_control(
            "Timeline", timelines, default="Monthly", label_visibility="collapsed"
        )
        or "Monthly"
    )
    res_type = c_type.selectbox(
        "Resource Type",
        ["All", "Paper", "Model", "Repo", "News", "Discussion", "Blog"],
        label_visibility="collapsed",
    )

    items = services.repo.compute_ranked_feed(
        timeline=timeline,
        min_score=cfg["min_score"],
        resource_type=res_type,
        settings=cfg,
    )
    st.caption(
        f"Showing **{len(items)}** ranked items · Window: **{timeline}** · Resource: `{res_type}` · Min Score: `{cfg['min_score']}`"
    )

    if not items:
        st.info(
            f"No `{res_type}` items found in **{timeline}**. Try widening the window to **Quarterly** or **All**, or click **Run Agent Sync**."
        )
        return

    for item in items:
        render_item_card(
            item, key_prefix="feed", services=services, active_provider=provider
        )
