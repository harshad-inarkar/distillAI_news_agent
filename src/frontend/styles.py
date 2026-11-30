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
    padding-top: 1.8rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px;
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

/* Fixed Full-Card Clickable Topic Buttons */
[class*="st-key-topic_card_"] button {
    width: 100% !important;
    min-height: 148px !important;
    padding: 1rem 1.1rem !important;
    background: linear-gradient(180deg, #121824 0%, #0E131C 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-start !important;
    justify-content: flex-start !important;
    text-align: left !important;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease !important;
}

[class*="st-key-topic_card_"] button > div {
    width: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-start !important;
    gap: 0.35rem !important;
}

[class*="st-key-topic_card_"] button p {
    margin: 0 !important;
    width: 100% !important;
    text-align: left !important;
    line-height: 1.35 !important;
    white-space: normal !important;
    word-break: break-word !important;
}

[class*="st-key-topic_card_"] button p:nth-child(1) {
    font-size: 0.7rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: #8B949E !important;
    font-weight: 600 !important;
}

[class*="st-key-topic_card_"] button p:nth-child(2) {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: #E6EDF3 !important;
}

[class*="st-key-topic_card_"] button p:nth-child(3) {
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: #2DD4BF !important;
    margin-top: 0.15rem !important;
}

[class*="st-key-topic_card_"] button p:nth-child(4) {
    font-size: 0.75rem !important;
    color: #94A3B8 !important;
}

[class*="st-key-topic_card_"] button:hover {
    transform: translateY(-2px) !important;
    border-color: var(--teal-primary) !important;
    background: var(--bg-surface-hover) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(20, 184, 166, 0.25) !important;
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
