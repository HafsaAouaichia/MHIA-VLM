"""
Section test cases — Jijel supprimé, Souk Ahras + Sidi Yahia ajoutés.
"""
import streamlit as st

TEST_CASES = [
    ("flood",      "🌊", "Algiers · Flood Oct 2021",             "flood", "tc-tag-f"),
    ("land",       "⛰️", "Algiers · Landslide &  Flood Nov 2021",   "land",  "tc-tag-l"),
    ("souk_ahras", "🚂", "Souk Ahras · Railway Landslide 2021",  "land",  "tc-tag-sa"),
    ("sidi_yahia", "🏔️", "Sidi Yahia · Urban Landslide 2017",    "land",  "tc-tag-sy"),
]


def render_testcase_section():
    st.markdown(
        '<div class="plain-heading" style="padding-top:18px;">'
        "ou utiliser un cas test préchargé"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div style="margin:0 24px;padding:0 0 8px;">', unsafe_allow_html=True)

    # 4 boutons sur 2 lignes de 2
    row1 = st.columns(2)
    row2 = st.columns(2)
    cols = row1 + row2

    for col, (sz_key, icon, name, color_sfx, tag_cls) in zip(cols, TEST_CASES):
        sel     = st.session_state.study_zone == sz_key
        sel_cls = f"sel-{'flood' if color_sfx == 'flood' else 'land'}" if sel else ""

        with col:
            st.markdown(f'<div class="tc-button {sel_cls}">', unsafe_allow_html=True)
            clicked = st.button(
                f"{icon}  {name}{'  ✓' if sel else ''}",
                key=f"btn_tc_{sz_key}",
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

            if clicked:
                st.session_state.study_zone        = sz_key
                st.session_state.custom_ready      = False
                st.session_state.vlm_result        = None
                st.session_state.has_results       = False
                st.session_state["_last_pdf_path"] = None
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


def render_launch_button():
    """Bouton principal de lancement."""
    st.markdown('<div style="padding:14px 24px 0;">', unsafe_allow_html=True)

    sz = st.session_state.study_zone
    if st.session_state.custom_ready:
        src = f"📤 {st.session_state.custom_name}"
    elif sz == "souk_ahras":
        src = "🚂 Souk Ahras · Railway Landslide 2021"
    elif sz == "sidi_yahia":
        src = "🏔️ Sidi Yahia · Urban Landslide 2017"
    elif sz == "land":
        src = "⛰️ Bolivhine · Landslide Nov 2021"
    else:
        src = "🌊 Algiers · Flood Oct 2021"

    run_btn = st.button(
        f"▷  Lancer l'analyse — {src}",
        type="primary",
        use_container_width=True,
        key="run_main",
    )
    st.markdown("</div>", unsafe_allow_html=True)
    return run_btn