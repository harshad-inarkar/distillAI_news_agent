import streamlit as st

from frontend.components.cards import render_item_card


def render_topics_view(services, cfg: dict, provider: str):
    if "selected_topic" not in st.session_state:
        st.session_state.selected_topic = None

    timelines = list(services.config.timeline_days.keys())

    if st.session_state.selected_topic:
        sel = st.session_state.selected_topic
        col_back, col_title = st.columns([1.1, 5])
        if col_back.button("← All Topics", use_container_width=True):
            st.session_state.selected_topic = None
            st.rerun()
        col_title.markdown(
            f"<h2 class='distill-title'>{sel['name']}</h2>"
            f"<div class='distill-subtitle'>{sel['category']}</div>",
            unsafe_allow_html=True,
        )

        topic_timeline = (
            st.segmented_control(
                "Topic Timeline",
                timelines,
                default="Monthly",
                label_visibility="collapsed",
            )
            or "Monthly"
        )
        items = services.repo.compute_ranked_feed(
            timeline=topic_timeline,
            min_score=cfg["min_score"],
            topic_filter=sel["name"],
            settings=cfg,
        )
        st.caption(f"**{len(items)}** items in **{sel['name']}** ({topic_timeline})")
        if not items:
            st.info(
                f"No items matching **{sel['name']}** in **{topic_timeline}**. Try **All**."
            )
            return
        for item in items:
            render_item_card(
                item,
                key_prefix=f"topic_{sel['key']}",
                services=services,
                active_provider=provider,
            )
        return

    st.markdown(
        """
        <div class="distill-header">
            <div>
                <h2 class="distill-title">Topics</h2>
                <div class="distill-subtitle">Dynamically clustered from your fetched feed and sorted by signal volume. Click any card to explore.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    topic_timeline = (
        st.segmented_control(
            "Topic Timeline", timelines, default="Monthly", label_visibility="collapsed"
        )
        or "Monthly"
    )

    topics = services.repo.get_dynamic_topics(
        timeline=topic_timeline, min_score=cfg["min_score"], settings=cfg
    )
    st.caption(f"**{len(topics)}** active topics ({topic_timeline})")

    if not topics:
        st.info("No topics yet. Click **Run Agent Sync** in the left panel.")
        return

    cols = st.columns(4)
    for idx, t in enumerate(topics):
        item_word = "item" if t["count"] == 1 else "items"
        card_label = (
            f":gray[{t['category']}]\n\n"
            f"**{t['name']}**\n\n"
            f":green[{t['count']} {item_word}] · ★ {t['top_score']}/10"
        )
        with cols[idx % 4]:
            if st.button(
                card_label,
                key=f"topic_card_{idx}_{t['key']}",
                use_container_width=True,
            ):
                st.session_state.selected_topic = t
                st.rerun()
