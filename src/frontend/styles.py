import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: #090C10;
    --bg-sidebar: #0C1017;
    --bg-surface: #11161F;
    --bg-surface-hover: #161D2A;
    --border-subtle: #1E2736;
    --border-teal: rgba(20, 184, 166, 0.45);
    --teal-primary: #14B8A6;
    --teal-bright: #2DD4BF;
    --teal-soft: rgba(20, 184, 166, 0.14);
    --text-primary: #E6EDF3;
    --text-muted: #8B949E;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

code, pre {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}

.stApp {
    background: radial-gradient(circle at 88% 0%, rgba(20, 184, 166, 0.06) 0%, transparent 42%),
                var(--bg-canvas);
}

.block-container {
    padding-top: 3.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Sidebar: Qdrant-style clean dark rail */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

[data-testid="stSidebarContent"] {
    padding-top: 1.1rem !important;
}

/* Left-aligned vertical nav items */
[data-testid="stSidebar"] [class*="st-key-nav_"] button {
    width: 100% !important;
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    gap: 0.6rem !important;
    text-align: left !important;
    border-radius: 8px !important;
    padding: 0.55rem 0.85rem !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
}

[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-muted) !important;
}

[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="secondary"]:hover {
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"] {
    background: var(--teal-soft) !important;
    border: 1px solid var(--border-teal) !important;
    color: var(--teal-bright) !important;
    font-weight: 600 !important;
}

/* Bottom sync status card in sidebar */
.sync-status-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.75rem 0.85rem;
    margin-top: 1.2rem;
}

.sync-status-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.3rem;
}

.status-dot-ok {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--teal-bright);
    box-shadow: 0 0 8px var(--teal-primary);
    display: inline-block;
}

.status-dot-idle {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #64748B;
    display: inline-block;
}

.sync-status-time {
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--text-primary);
    line-height: 1.35;
}

.sync-status-hint {
    font-size: 0.76rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
}

/* Elevated feed & settings cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    transition: border-color 0.16s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(45, 212, 191, 0.32) !important;
}

/* Seamless Topic Cards (No Absolute Overlay — Native Scroll Safe) */
[class*="st-key-topic_card_"] {
    gap: 0 !important;
    margin-bottom: 1rem !important;
}

[class*="st-key-topic_card_"] > [data-testid="stElementContainer"] {
    margin-bottom: 0 !important;
}

.topic-card-box {
    min-height: 152px;
    padding: 1rem 1.1rem 0.85rem 1.1rem;
    background: linear-gradient(180deg, #121824 0%, #0D121B 100%);
    border: 1px solid var(--border-subtle);
    border-bottom: none;
    border-radius: 12px 12px 0 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.7rem;
    transition: border-color 0.16s ease, background 0.16s ease;
}

.topic-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.topic-cat {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.topic-score {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--teal-bright);
    background: var(--teal-soft);
    border: 1px solid var(--border-teal);
    border-radius: 6px;
    padding: 0.12rem 0.45rem;
    white-space: nowrap;
}

.topic-card-mid {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.topic-name {
    font-size: 1.04rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.3;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.topic-total {
    font-size: 0.8rem;
    color: var(--text-muted);
}

.topic-card-footer {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    padding-top: 0.55rem;
    border-top: 1px solid var(--border-subtle);
}

.topic-type-pill {
    font-size: 0.72rem;
    color: #CBD5E1;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.14rem 0.48rem;
}

.topic-type-pill b {
    color: var(--teal-bright);
    font-weight: 600;
}

/* Integrated footer action bar flush with card */
[class*="st-key-topic_btn_"] button {
    width: 100% !important;
    border-radius: 0 0 12px 12px !important;
    border: 1px solid var(--border-subtle) !important;
    border-top: 1px solid #1A2332 !important;
    background: #0B1018 !important;
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1.1rem !important;
    justify-content: space-between !important;
    transition: all 0.15s ease !important;
}

[class*="st-key-topic_card_"]:hover .topic-card-box {
    border-color: var(--teal-primary);
    background: var(--bg-surface-hover);
}

[class*="st-key-topic_card_"]:hover [class*="st-key-topic_btn_"] button {
    border-color: var(--teal-primary) !important;
    background: var(--teal-soft) !important;
    color: var(--teal-bright) !important;
}

/* Starter prompt chips in Ask DistillAI */
[class*="st-key-ask_chip_"] button {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.75rem 0.9rem !important;
    font-size: 0.86rem !important;
}

[class*="st-key-ask_chip_"] button:hover {
    border-color: var(--teal-primary) !important;
    background: var(--teal-soft) !important;
    color: var(--teal-bright) !important;
}

/* Headers & Chips */
.distill-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
}

.distill-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0;
}

.distill-subtitle {
    color: var(--text-muted);
    font-size: 0.88rem;
    margin-top: 0.2rem;
}

.teal-pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: var(--teal-soft);
    border: 1px solid var(--border-teal);
    color: var(--teal-bright);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}

.card-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
    margin: 0.35rem 0 0.55rem 0;
}

.meta-chip {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.14rem 0.5rem;
    font-size: 0.74rem;
    color: #C9D1D9;
}

.meta-chip-teal {
    background: var(--teal-soft);
    border: 1px solid var(--border-teal);
    border-radius: 6px;
    padding: 0.14rem 0.5rem;
    font-size: 0.74rem;
    color: var(--teal-bright);
    font-weight: 600;
}

.why-box {
    background: rgba(20, 184, 166, 0.07);
    border-left: 3px solid var(--teal-primary);
    border-radius: 0 8px 8px 0;
    padding: 0.65rem 0.9rem;
    margin-top: 0.6rem;
    font-size: 0.9rem;
    color: #D2DCE6;
}
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
