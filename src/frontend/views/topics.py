import html
import re

import streamlit as st

from frontend.components.cards import render_item_card


def _clean_category(raw: str) -> str:
    return re.sub(r"^[^\w]+", "", raw).strip() or "Research"


def _render_type_pills_html(type_counts: dict[str, int]) -> str:
    if not type_counts:
        return "<span class='topic-type-pill'>Signals</span>"
    ordered = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "".join(
        f"<span class='topic-type-pill'>{html.escape(rtype)} <b>{cnt}</b></span>"
        for rtype, cnt in ordered
    )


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
            f"<h2 class='distill-title'>{html.escape(sel['name'])}</h2>"
            f"<div class='distill-subtitle'>{html.escape(_clean_category(sel['category']))}</div>",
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
    for row_start in range(0, len(topics), 3):
        row_topics = topics[row_start : row_start + 3]
        cols = st.columns(3)
        for col_idx, t in enumerate(row_topics):
            idx = row_start + col_idx
            item_word = "signal" if t["count"] == 1 else "signals"
            cat_clean = html.escape(_clean_category(t["category"]))
            name_safe = html.escape(t["name"])
            pills_html = _render_type_pills_html(t.get("type_counts", {}))

            with cols[col_idx], st.container(key=f"topic_card_{idx}"):
                st.markdown(
                    f"""
                    <div class="topic-card-box">
                        <div class="topic-card-top">
                            <span class="topic-cat">{cat_clean}</span>
                            <span class="topic-score">{t["top_score"]}/10</span>
                        </div>
                        <div class="topic-card-mid">
                            <div class="topic-name">{name_safe}</div>
                            <div class="topic-total">{t["count"]} {item_word}</div>
                        </div>
                        <div class="topic-card-footer">
                            {pills_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "Explore signals",
                    key=f"topic_btn_{idx}",
                    icon=":material/arrow_forward:",
                    use_container_width=True,
                ):
                    st.session_state.selected_topic = t
                    st.rerun()
