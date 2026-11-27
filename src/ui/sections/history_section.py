"""
Section historique — bouton reset + historique des analyses.
Noms de fonctions : render_history_section() et render_history_pre_results()
"""
import streamlit as st


def render_history_section():
    """Bouton reset + bouton historique (bas de page, après résultats)."""
    st.markdown(
        '<div style="padding:0 24px 24px;display:flex;gap:10px;">',
        unsafe_allow_html=True,
    )
    rc1, rc2 = st.columns([2, 1])

    with rc1:
        if st.button("🔄 Nouvelle analyse", key="btn_reset"):
            from src.ui.session import reset_session
            reset_session()
            st.rerun()

    with rc2:
        if st.button(
            "📋 Historique des analyses",
            key="btn_hist",
            type="secondary",
        ):
            st.session_state["_show_history"] = not st.session_state.get(
                "_show_history", False
            )
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.get("_show_history"):
        _render_history_list()


def render_history_pre_results():
    """Historique accessible AVANT le premier lancement (état vide)."""
    st.markdown(
        '<div style="padding:12px 24px 24px;text-align:right;">',
        unsafe_allow_html=True,
    )
    if st.button("📋 Voir l'historique", key="hist_pre", type="secondary"):
        st.session_state["_show_history"] = not st.session_state.get(
            "_show_history", False
        )
        st.rerun()

    if st.session_state.get("_show_history"):
        _render_history_list()

    st.markdown("</div>", unsafe_allow_html=True)


def _render_history_list():
    try:
        from src.history.analysis_history import load_history

        history = load_history()
        if not history:
            st.info("Aucune analyse sauvegardée.")
            return

        for rec in reversed(history[:5]):
            sv = rec.get("vlm", {}).get("severity", "—")
            sc = {
                "critical": "#ef4444",
                "high":     "#f59e0b",
                "moderate": "#3b82f6",
                "low":      "#22c55e",
            }.get(sv, "#3b82f6")
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;'
                f"padding:8px 0;border-bottom:1px solid var(--border);"
                f'font-family:var(--mono);font-size:10px;">'
                f'<span style="color:var(--dim)">#{rec.get("id","?")}</span>'
                f'<span style="color:var(--text);flex:1;">{rec.get("event_name","—")}</span>'
                f'<span style="color:var(--dim)">{str(rec.get("timestamp",""))[:16]}</span>'
                f'<span style="color:{sc};font-weight:700;">{sv.upper()}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
    except Exception as e:
        st.warning(f"Historique indisponible: {e}")