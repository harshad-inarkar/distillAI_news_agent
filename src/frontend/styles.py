import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: #090C10;
    --bg-surface: #11161D;
    --bg-surface-hover: #161D27;
    --border-subtle: #1F2937;
    --border-teal: rgba(20, 184, 166, 0.45);
    --teal-primary: #14B8A6;
    --teal-bright: #2DD4BF;
    --teal-soft: rgba(20, 184, 166, 0.12);
    --text-primary: #E6EDF3;
    --text-muted: #8B949E;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

code, pre {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}

/* Main canvas & spacing */
.stApp {
    background: radial-gradient(circle at 85% 0%, rgba(20, 184, 166, 0.07) 0%, transparent 40%),
                var(--bg-canvas);
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1180px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0B0F14 !important;
    border-right: 1px solid var(--border-subtle) !important;
}

/* Vertical nav buttons in sidebar */
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 8px !important;
    padding: 0.55rem 0.85rem !important;
    font-weight: 500 !important;
    transition: all 0.16s ease !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-muted) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background: var(--bg-surface) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--teal-soft) !important;
    border: 1px solid var(--border-teal) !important;
    color: var(--teal-bright) !important;
    font-weight: 600 !important;
}

/* Sync CTA button highlight */
.st-key-sidebar_sync_btn button {
    justify-content: center !important;
    background: linear-gradient(135deg, #0D9488, #14B8A6) !important;
    color: #041311 !important;
    border: none !important;
    font-weight: 700 !important;
}

.st-key-sidebar_sync_btn button:hover {
    filter: brightness(1.1);
    box-shadow: 0 0 18px rgba(20, 184, 166, 0.35);
}

/* Elevated feed & settings cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    transition: border-color 0.18s ease, background-color 0.18s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(45, 212, 191, 0.32) !important;
}

/* Full-card clickable Topic buttons */
[class*="st-key-topic_card_"] button {
    width: 100% !important;
    min-height: 132px !important;
    padding: 1rem 1.1rem !important;
    background: linear-gradient(180deg, #121821 0%, #0E131B 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    text-align: left !important;
    align-items: flex-start !important;
    justify-content: flex-start !important;
    white-space: pre-wrap !important;
    line-height: 1.45 !important;
    color: var(--text-primary) !important;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease !important;
}

[class*="st-key-topic_card_"] button:hover {
    transform: translateY(-2px) !important;
    border-color: var(--teal-primary) !important;
    background: var(--bg-surface-hover) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(20, 184, 166, 0.25) !important;
}

[class*="st-key-topic_card_"] button p {
    text-align: left !important;
    margin: 0 !important;
}

/* Starter prompt chips in Ask DistillAI */
[class*="st-key-ask_chip_"] button {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    text-align: left !important;
    padding: 0.7rem 0.9rem !important;
    font-size: 0.88rem !important;
    transition: border-color 0.15s ease, background 0.15s ease !important;
}

[class*="st-key-ask_chip_"] button:hover {
    border-color: var(--teal-primary) !important;
    background: var(--teal-soft) !important;
    color: var(--teal-bright) !important;
}

/* Custom badges & headers */
.distill-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1rem;
}

.distill-title {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0;
}

.distill-subtitle {
    color: var(--text-muted);
    font-size: 0.9rem;
    margin-top: 0.2rem;
}

.teal-pill {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: var(--teal-soft);
    border: 1px solid var(--border-teal);
    color: var(--teal-bright);
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.card-meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
    margin: 0.35rem 0 0.55rem 0;
    font-size: 0.8rem;
    color: var(--text-muted);
}

.meta-chip {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 0.12rem 0.48rem;
    font-size: 0.75rem;
    color: #C9D1D9;
}

.meta-chip-teal {
    background: var(--teal-soft);
    border: 1px solid var(--border-teal);
    border-radius: 6px;
    padding: 0.12rem 0.48rem;
    font-size: 0.75rem;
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


def inject_styles():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
