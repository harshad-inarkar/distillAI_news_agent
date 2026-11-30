import html

import streamlit as st


def render_item_card(
    item: dict, key_prefix: str, services, active_provider: str
) -> None:
    _ = services.config.resource_icons
    with st.container(border=True):
        c1, c2 = st.columns([5.3, 1])
        with c1:
            res_type = html.escape(str(item.get("resource_type", "News")))
            rank = item.get("rank_score", item["relevance_score"])
            pub = html.escape(str(item.get("published_date", "")))
            plat = html.escape(str(item.get("platform", "Other")))
            src = html.escape(str(item["source_name"]))
            boost_html = (
                "<span class='meta-chip-teal'>Boosted</span>"
                if item.get("boost_hits", 0) > 0
                else ""
            )

            st.markdown(f"#### [{item['title']}]({item['url']})")
            st.markdown(
                f"""
                <div class="card-meta-row">
                    <span class="meta-chip-teal">{res_type}</span>
                    <span class="meta-chip-teal">{rank}/10</span>
                    <span class="meta-chip">{pub}</span>
                    <span class="meta-chip">{plat} · {src}</span>
                    {boost_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            eng = []
            if item.get("stars", 0) > 0:
                eng.append(f":material/star: **{item['stars']:,}**")
            if item.get("upvotes", 0) > 0:
                eng.append(f":material/arrow_upward: **{item['upvotes']:,}**")
            if item.get("likes", 0) > 0:
                eng.append(f":material/favorite: **{item['likes']:,}**")
            if item.get("downloads", 0) > 0:
                eng.append(f":material/download: **{item['downloads']:,}**")
            if item.get("comments", 0) > 0:
                eng.append(f":material/chat_bubble_outline: **{item['comments']:,}**")
            if eng:
                st.caption("  ·  ".join(eng))

            tags = [t.strip() for t in (item.get("tags") or "").split(",") if t.strip()]
            if tags:
                st.caption(" ".join(f"`#{t}`" for t in tags))

        with c2:
            b1, b2 = st.columns(2)
            up_active = item.get("feedback") == 1
            dn_active = item.get("feedback") == -1
            for btn, icon, is_active, vote in [
                (b1, ":material/thumb_up:", up_active, +1),
                (b2, ":material/thumb_down:", dn_active, -1),
            ]:
                if btn.button(
                    "",
                    key=f"{key_prefix}_{vote}_{item['id']}",
                    icon=icon,
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    changed, should_refresh = services.repo.record_feedback(
                        item["id"], vote
                    )
                    if changed:
                        if should_refresh:
                            services.pipeline.refresh_persona_profile(
                                provider=active_provider
                            )
                        st.rerun()

        st.markdown(item["summary"])
        why_escaped = html.escape(str(item["why_it_matters"]))
        st.markdown(
            f"<div class='why-box'><strong style='color:#2DD4BF;'>Why it matters:</strong> {why_escaped}</div>",
            unsafe_allow_html=True,
        )
