"""
Layout principal — orchestrateur de toutes les sections.
render_app() est appelé par app.py.
"""
import streamlit as st

from src.ui.sections.hero_section      import render_hero
from src.ui.sections.upload_section    import render_upload_section
from src.ui.sections.testcase_section  import render_testcase_section, render_launch_button
from src.ui.sections.pipeline_section  import run_pipeline
from src.ui.sections.results_section   import render_results_section
from src.ui.sections.vlm_section       import render_vlm_section
from src.ui.sections.coupling_section  import render_coupling
from src.ui.sections.history_section   import render_history_section, render_history_pre_results


def render_app():
    # ── Hero ─────────────────────────────────────────────────────────────────
    render_hero()

    # ── Zone 01 : Upload + test cases + launch ───────────────────────────────
    st.markdown('<div class="zone-lbl"></div>', unsafe_allow_html=True)

    render_upload_section()

    st.markdown('<div style="height:2px;"></div>', unsafe_allow_html=True)

    render_testcase_section()

    # ✅ Vérifier si le bouton Analyse doit être activé
    is_custom = st.session_state.custom_ready
    preprocess_ok = st.session_state.get("preprocess_status") == "success"
    
    # ✅ Pour les cas préchargés (non custom), toujours activé
    # Pour les cas custom, activé uniquement si preprocess réussi
    run_btn = render_launch_button()

    # ── Déclenchement pipeline ────────────────────────────────────────────────
    if run_btn:
        run_pipeline()   # remplit session_state puis appelle st.rerun()

    # ── Séparateur ───────────────────────────────────────────────────────────
    st.markdown('<hr style="margin:16px 24px 0;">', unsafe_allow_html=True)

    # ── Résultats ────────────────────────────────────────────────────────────
    if not st.session_state.has_results:
        st.markdown("""
        <div style="text-align:center;padding:60px 24px;">
          <div style="font-size:48px;color:var(--dim2);margin-bottom:14px;">⚡</div>
          <div style="font-family:var(--sans);font-size:18px;font-weight:600;
                      color:var(--dim);margin-bottom:6px;">Ready for analysis</div>
          <div style="font-family:var(--mono);font-size:11px;color:var(--dim2);">
            Sélectionnez un test case · Lancez le pipeline
          </div>
        </div>""", unsafe_allow_html=True)
        render_history_pre_results()
        return

    # Zones 02-04 : tiles + carte + zones prioritaires + disambiguation
    render_results_section()

    # Zone VLM : sélecteur mode + generate + SITREP + downloads
    render_vlm_section()

    # Zone 05 : VLM-PINN coupling
    render_coupling()

    # Reset + historique
    render_history_section()