from datetime import datetime

import streamlit as st

NAV_ITEMS = [
    ("Feed", "Feed", ":material/dynamic_feed:"),
    ("Ask DistillAI", "Ask DistillAI", ":material/auto_awesome:"),
    ("Topics", "Topics", ":material/grid_view:"),
    ("Sources", "Sources", ":material/hub:"),
    ("Settings", "Settings", ":material/settings:"),
]

BRAND_SVG = """
<div style="display:flex;align-items:center;gap:10px;padding:0.2rem 0.25rem 1.1rem 0.25rem;
            border-bottom:1px solid #1E2736;margin-bottom:0.9rem;">
    <svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="2" y="2" width="24" height="24" rx="6" fill="rgba(20,184,166,0.16)" stroke="#14B8A6" stroke-width="1.8"/>
        <path d="M9 14.5L13 10.5L15.5 13L19.5 9" stroke="#2DD4BF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M9 19H19" stroke="#14B8A6" stroke-width="1.8" stroke-linecap="round"/>
    </svg>
    <span style="font-size:1.2rem;font-weight:700;color:#E6EDF3;letter-spacing:-0.02em;">
        Distill<span style="color:#2DD4BF;">AI</span>
    </span>
</div>
"""


def _format_sync_time(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str).astimezone()
        return dt.strftime("%b %d, %Y · %I:%M %p")
    except Exception:
        return iso_str[:16]


def render_sidebar(services, cfg: dict) -> str:
    _ = cfg
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Feed"

    with st.sidebar:
        st.markdown(BRAND_SVG, unsafe_allow_html=True)

        for page_key, label, icon in NAV_ITEMS:
            is_active = st.session_state.active_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                icon=icon,
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = page_key
                st.rerun()

        last_sync = _format_sync_time(services.repo.sqlite.get_last_sync_at())
        if last_sync:
            st.markdown(
                f"""
                <div class="sync-status-card">
                    <div class="sync-status-label">
                        <span class="status-dot-ok"></span> Last Synced
                    </div>
                    <div class="sync-status-time">{last_sync}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="sync-status-card">
                    <div class="sync-status-label">
                        <span class="status-dot-idle"></span> Not Synced Yet
                    </div>
                    <div class="sync-status-hint">
                        Open Settings to run your first Agent Sync.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return st.session_state.active_page
