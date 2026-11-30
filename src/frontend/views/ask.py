import streamlit as st


def _build_starter_prompts(services, cfg: dict) -> list[str]:
    top_items = services.repo.compute_ranked_feed(
        timeline="Monthly", min_score=cfg["min_score"], settings=cfg
    )[:3]
    prompts = []
    for it in top_items:
        short_title = it["title"][:55].rstrip(" -:")
        prompts.append(f"Summarize key findings from: {short_title}")
    if len(prompts) < 3:
        prompts.extend(
            [
                "What are the top open-weight model releases in my feed?",
                "Summarize the latest Indian Sovereign AI updates.",
                "Which papers in my feed focus on inference or efficiency?",
            ]
        )
    return prompts[:3]


def _run_question(services, question: str, provider: str):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving & verifying groundedness..."):
            reply = services.rag.answer(
                question,
                chat_history=st.session_state.rag_messages,
                provider=provider,
            )
        st.markdown(reply)
    st.session_state.rag_messages.append({"role": "user", "content": question})
    st.session_state.rag_messages.append({"role": "assistant", "content": reply})


def render_ask_view(services, cfg: dict, provider: str):
    col_h, col_clr = st.columns([5, 1])
    with col_h:
        st.markdown(
            """
            <div class="distill-header" style="margin-bottom:0.4rem;">
                <div>
                    <h2 class="distill-title">Ask Distill<span style="color:#2DD4BF;">AI</span></h2>
                    <div class="distill-subtitle">Strictly grounded conversational RAG over your curated feed. Out-of-scope queries are automatically blocked.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_clr:
        st.write("")
        if st.button(
            "Clear", icon=":material/delete_outline:", use_container_width=True
        ):
            st.session_state.rag_messages = []
            st.rerun()

    st.markdown(
        "<span class='teal-pill'>3-LAYER GROUNDEDNESS GUARDRAIL ACTIVE</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    if "rag_messages" not in st.session_state:
        st.session_state.rag_messages = []

    pending_prompt = None

    # Clean empty-state hero with clickable starter chips
    if not st.session_state.rag_messages:
        st.caption("Try asking about your latest curated signals:")
        chips = _build_starter_prompts(services, cfg)
        cols = st.columns(3)
        for idx, chip_text in enumerate(chips):
            with cols[idx]:
                if st.button(
                    chip_text,
                    key=f"ask_chip_{idx}",
                    icon=":material/chat_bubble_outline:",
                    use_container_width=True,
                ):
                    pending_prompt = chip_text

    # Render conversation history
    for msg in st.session_state.rag_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Execute clicked chip or bottom-pinned chat input
    user_q = st.chat_input("Ask about papers, models, repos, or follow up...")
    active_q = pending_prompt or user_q
    if active_q:
        _run_question(services, active_q, provider)
        if pending_prompt:
            st.rerun()
