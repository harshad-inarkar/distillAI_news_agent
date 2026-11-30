import streamlit as st


def render_item_card(item: dict, key_prefix: str, services, active_provider: str):
    icons = services.config.resource_icons
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        with c1:
            badge = icons.get(item.get("resource_type", "News"), "📰 News")
            st.markdown(f"### [{item['title']}]({item['url']})")
            meta_parts = [
                f"`{badge}`",
                f"📅 **{item.get('published_date', '')}**",
                f"**{item.get('platform', 'Other')}** · {item['source_name']}",
                f"🏆 Rank: `{item.get('rank_score', item['relevance_score'])}/10`",
            ]
            if item.get("boost_hits", 0) > 0:
                meta_parts.append("⚡ `Keyword Boosted`")
            st.caption(" · ".join(meta_parts))

            eng = []
            if item.get("stars", 0) > 0:
                eng.append(f"⭐ **{item['stars']:,}** stars")
            if item.get("upvotes", 0) > 0:
                eng.append(f"▲ **{item['upvotes']:,}** upvotes")
            if item.get("likes", 0) > 0:
                eng.append(f"❤️ **{item['likes']:,}** likes")
            if item.get("downloads", 0) > 0:
                eng.append(f"⬇️ **{item['downloads']:,}** downloads")
            if item.get("comments", 0) > 0:
                eng.append(f"💬 **{item['comments']:,}**")
            if eng:
                st.caption("  |  ".join(eng))

            tags = [t.strip() for t in (item.get("tags") or "").split(",") if t.strip()]
            if tags:
                st.caption(" ".join(f"`#{t}`" for t in tags))

        with c2:
            b1, b2 = st.columns(2)
            up_label = "👍 ✓" if item.get("feedback") == 1 else "👍"
            dn_label = "👎 ✓" if item.get("feedback") == -1 else "👎"
            for btn, label, vote, msg in [
                (b1, up_label, +1, "Boosted topic centroid & source trust!"),
                (b2, dn_label, -1, "Penalized noise centroid & source trust."),
            ]:
                if btn.button(label, key=f"{key_prefix}_{vote}_{item['id']}"):
                    changed, should_refresh = services.repo.record_feedback(
                        item["id"], vote
                    )
                    if not changed:
                        st.toast("Vote already recorded.")
                    else:
                        st.toast(msg)
                        if should_refresh:
                            services.pipeline.refresh_persona_profile(
                                provider=active_provider
                            )
                            st.toast("🧠 Auto-updated Semantic Persona Profile!")
                        st.rerun()

        st.markdown(item["summary"])
        st.info(f"**Why it matters:** {item['why_it_matters']}")
