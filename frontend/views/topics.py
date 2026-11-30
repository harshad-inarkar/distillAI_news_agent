import streamlit as st

from frontend.components.cards import render_item_card


def render_topics_view(services, cfg: dict, provider: str):
    if "selected_topic" not in st.session_state:
        st.session_state.selected_topic = None

    timelines = list(services.config.timeline_days.keys())
    topic_timeline = (
        st.segmented_control(
            "Topic Timeline", timelines, default="Monthly", label_visibility="collapsed"
        )
        or "Monthly"
    )

    if st.session_state.selected_topic:
        sel = st.session_state.selected_topic
        col_back, col_title = st.columns([1.2, 5])
        if col_back.button("← All Topics", use_container_width=True):
            st.session_state.selected_topic = None
            st.rerun()
        col_title.subheader(f"{sel['category']} · {sel['name']} ({topic_timeline})")

        items = services.repo.compute_ranked_feed(
            timeline=topic_timeline,
            min_score=cfg["min_score"],
            topic_filter=sel["name"],
            settings=cfg,
        )
        if not items:
            st.info(
                f"No items matching **{sel['name']}** in **{topic_timeline}**. Try **All**."
            )
        for item in items:
            render_item_card(
                item,
                key_prefix=f"topic_{sel['key']}",
                services=services,
                active_provider=provider,
            )
    else:
        topics = services.repo.get_dynamic_topics(
            timeline=topic_timeline, min_score=cfg["min_score"], settings=cfg
        )
        st.caption(
            f"**{len(topics)}** dynamic topics extracted from your fetched feed — sorted by volume ({topic_timeline})."
        )
        if not topics:
            st.info(
                "No topics yet. Click **Run Agent Sync** in the sidebar to populate your feed."
            )
            return

        cols = st.columns(4)
        for idx, t in enumerate(topics):
            with cols[idx % 4], st.container(border=True):
                st.caption(t["category"])
                st.markdown(f"#### {t['name']}")
                st.caption(
                    f"📰 **{t['count']}** item{'s' if t['count'] != 1 else ''} · Top Rank `{t['top_score']}/10`"
                )
                if st.button(
                    "Open Feed →",
                    key=f"dyn_topic_{t['key']}",
                    use_container_width=True,
                ):
                    st.session_state.selected_topic = t
                    st.rerun()
