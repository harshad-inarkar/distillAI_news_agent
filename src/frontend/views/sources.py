import streamlit as st


def render_sources_view(services) -> None:
    col_sh, col_test = st.columns([4.2, 1.5], vertical_alignment="center")
    with col_sh:
        st.markdown(
            """
            <div class="distill-header" style="margin-bottom:0.4rem;">
                <div>
                    <h2 class="distill-title">Sources</h2>
                    <div class="distill-subtitle">Manage active feeds, trust scores, and endpoint health across supported platforms.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_test:
        if st.button(
            "Test Active Links",
            icon=":material/network_check:",
            use_container_width=True,
        ):
            with st.spinner("Testing all active source endpoints..."):
                _, rep = services.ingestor.fetch_all(max_per_source=1)
            st.session_state.last_fetch_report = rep
            for sname, stat in rep.items():
                (st.success if stat.startswith("OK") else st.error)(
                    f"**{sname}** → {stat}"
                )

    sources = services.repo.sqlite.get_sources(only_supported=True)
    grouped: dict[str, list[dict]] = {}
    for s in sources:
        grouped.setdefault(s["platform"], []).append(s)

    for plat in services.config.supported_platforms:
        plat_sources = grouped.get(plat, [])
        if not plat_sources:
            continue
        active_cnt = sum(1 for x in plat_sources if x["active"])
        with st.expander(
            f"**{plat}** ({active_cnt}/{len(plat_sources)} active)",
            expanded=(active_cnt > 0),
        ):
            for src in plat_sources:
                col_a, col_b, col_c = st.columns([4, 2, 1])
                col_a.markdown(f"**{src['name']}** · `{src['category']}`")
                col_b.progress(
                    src["trust_score"], text=f"Trust: {int(src['trust_score'] * 100)}%"
                )
                is_on = col_c.toggle(
                    "On", value=bool(src["active"]), key=f"src_{src['id']}"
                )
                if is_on != bool(src["active"]):
                    services.repo.sqlite.toggle_source(src["id"], is_on)
                    st.rerun()

    st.divider()
    with st.expander("+ Add Source (Supported Platforms Only)", expanded=False):
        sel_plat = st.selectbox("Platform", services.config.supported_platforms)
        tpl = services.config.platform_templates[sel_plat]
        cats = ["Papers", "Repos", "Releases", "News", "Blogs", "Community", "Launches"]
        new_name = st.text_input(
            "Source Name", placeholder=f"e.g., {sel_plat}: Custom AI Feed"
        )
        new_url = st.text_input("Feed / API URL", value=tpl["url"])
        new_cat = st.selectbox("Category", cats, index=cats.index(tpl["category"]))
        if st.button("Add Source", type="primary") and new_name and new_url:
            services.repo.sqlite.add_source(
                new_name,
                sel_plat,
                tpl["source_type"],
                new_url,
                category=new_cat,
                active=1,
            )
            st.success(f"Added **{new_name}** under **{sel_plat}**!")
            st.rerun()
