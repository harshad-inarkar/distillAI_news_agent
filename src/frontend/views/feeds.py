import streamlit as st

from frontend.components.cards import render_item_card


def render_feeds_view(services, cfg: dict, provider: str):
    timelines = list(services.config.timeline_days.keys())
    c_time, c_type, c_rag = st.columns([3.5, 1.8, 1.4])
    timeline = (
        c_time.segmented_control(
            "Timeline", timelines, default="Monthly", label_visibility="collapsed"
        )
        or "Monthly"
    )
    res_type = c_type.selectbox(
        "Resource Type",
        ["All", "Paper", "Model", "Repo", "News", "Discussion", "Blog"],
        label_visibility="collapsed",
    )
    rag_mode = c_rag.toggle("💬 Ask Feed (RAG)", value=False)

    if rag_mode:
        col_h, col_clr = st.columns([5, 1])
        col_h.subheader("💬 Ask Your Feed (Strictly Grounded RAG)")
        if col_clr.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.rag_messages = []
            st.rerun()

        if "rag_messages" not in st.session_state:
            st.session_state.rag_messages = []

        if not st.session_state.rag_messages:
            st.caption(
                "Answers strictly from your curated DistillAI feed. Out-of-scope and ungrounded code requests are blocked."
            )

        for msg in st.session_state.rag_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if q := st.chat_input("Ask about papers, models, repos, or follow up..."):
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Verifying & synthesizing from your feed..."):
                    reply = services.rag.answer(
                        q, chat_history=st.session_state.rag_messages, provider=provider
                    )
                st.markdown(reply)
            st.session_state.rag_messages.append({"role": "user", "content": q})
            st.session_state.rag_messages.append(
                {"role": "assistant", "content": reply}
            )
    else:
        items = services.repo.compute_ranked_feed(
            timeline=timeline,
            min_score=cfg["min_score"],
            resource_type=res_type,
            settings=cfg,
        )
        st.caption(
            f"Showing **{len(items)}** ranked items for **{timeline}** (Resource: `{res_type}` · Min Score: `{cfg['min_score']}`)"
        )
        if not items:
            st.info(
                f"No `{res_type}` items found in **{timeline}**. Try **Quarterly** or **All**, or click **Run Agent Sync**."
            )
        for item in items:
            render_item_card(
                item, key_prefix="feed", services=services, active_provider=provider
            )
