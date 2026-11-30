import streamlit as st

from frontend.components.cards import render_item_card

ALL_OPTION = "Select All"
RESOURCE_TYPES = ["Paper", "Model", "Repo", "News", "Discussion", "Blog"]


def _resolve_selection(selected: list[str], all_values: list[str]) -> list[str] | None:
    if not selected or ALL_OPTION in selected:
        return None
    return [v for v in selected if v in all_values]


def render_feeds_view(services, cfg: dict, provider: str) -> None:
    st.markdown(
        """
        <div class="distill-header">
            <div>
                <h2 class="distill-title">Signal Feed</h2>
                <div class="distill-subtitle">Ranked AI papers, models, repositories, and sovereign AI updates.</div>
            </div>
            <span class="teal-pill">LIVE RANKING</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    timelines = list(services.config.timeline_days.keys())
    timeline = (
        st.segmented_control(
            "Timeline", timelines, default="Monthly", label_visibility="collapsed"
        )
        or "Monthly"
    )

    platforms_all = services.config.supported_platforms
    f1, f2 = st.columns(2)
    sel_platforms = f1.multiselect(
        "Platforms",
        options=[ALL_OPTION, *platforms_all],
        default=[ALL_OPTION],
        placeholder="Select platforms...",
    )
    sel_types = f2.multiselect(
        "Resource Types",
        options=[ALL_OPTION, *RESOURCE_TYPES],
        default=[ALL_OPTION],
        placeholder="Select resource types...",
    )

    active_platforms = _resolve_selection(sel_platforms, platforms_all)
    active_types = _resolve_selection(sel_types, RESOURCE_TYPES)

    items = services.repo.compute_ranked_feed(
        timeline=timeline,
        min_score=cfg["min_score"],
        platforms=active_platforms,
        resource_types=active_types,
        settings=cfg,
    )

    plat_label = (
        "All Platforms"
        if active_platforms is None
        else f"{len(active_platforms)} platform(s)"
    )
    type_label = "All Types" if active_types is None else ", ".join(active_types)
    st.caption(
        f"Showing **{len(items)}** items · **{timeline}** · `{plat_label}` · `{type_label}`"
    )

    if not items:
        st.info(
            "No items match your active filters. Widen the timeline, adjust filters, or run Agent Sync in Settings."
        )
        return

    for item in items:
        render_item_card(
            item, key_prefix="feed", services=services, active_provider=provider
        )
