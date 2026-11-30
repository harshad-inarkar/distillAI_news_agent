import re

import streamlit as st

from frontend.components.cards import render_item_card


def _clean_category(raw: str) -> str:
    return re.sub(r"^[^\w]+", "", raw).strip() or "Research"


def _format_type_breakdown(type_counts: dict[str, int]) -> str:
    if not type_counts:
        return ""
    ordered = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return " · ".join(f"{rtype}: {cnt}" for rtype, cnt in ordered)


def render_topics_view(services, cfg: dict, provider: str) -> None:
    if "selected_topic" not in st.session_state:
        st.session_state.selected_topic = None

    timelines = list(services.config.timeline_days.keys())

    if st.session_state.selected_topic:
        sel = st.session_state.selected_topic
        col_back, col_title = st.columns([1.2, 5])
        if col_back.button(
            "All Topics",
            icon=":material/arrow_back:",
            use_container_width=True,
        ):
            st.session_state.selected_topic = None
            st.rerun()
        col_title.markdown(
            f"<h2 class='distill-title'>{sel['name']}</h2>"
            f"<div class='distill-subtitle'>{_clean_category(sel['category'])}</div>",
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
                <div class="distill-subtitle">Dynamically clustered from your feed and sorted by volume. Click any card to view items.</div>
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
        st.info("No topics yet. Open **Settings** to run Agent Sync.")
        return

    cols = st.columns(3)
    for idx, t in enumerate(topics):
        item_word = "item" if t["count"] == 1 else "items"
        cat_clean = _clean_category(t["category"])
        breakdown = _format_type_breakdown(t.get("type_counts", {}))
        card_label = (
            f"{cat_clean}\n\n"
            f"{t['name']}\n\n"
            f"{t['count']} {item_word} · Top {t['top_score']}/10\n\n"
            f"{breakdown}"
        )
        with cols[idx % 3]:
            if st.button(
                card_label,
                key=f"topic_card_{idx}_{t['key']}",
                use_container_width=True,
            ):
                st.session_state.selected_topic = t
                st.rerun()
