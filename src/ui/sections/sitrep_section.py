"""
sitrep_section.py
Section d'affichage des SITREPs dans l'interface Streamlit
"""
import streamlit as st
import json
from datetime import datetime

from src.vlm.sitrep_generator import SITREPGenerator
from src.vlm.prompts import build_sitrep_prompt
from src.metrics.performance import compute_all_metrics


def render_sitrep_section():
    """Affiche la section SITREP"""
    st.markdown("## 📋 Situation Report (SITREP)")
    
    # Vérifier que les résultats sont disponibles
    if not st.session_state.get("has_results", False):
        st.info("🔍 Lancez d'abord le pipeline pour générer un SITREP")
        return
    
    # Récupérer les données
    flood_stats = st.session_state.get("flood_stats", {})
    ls_stats = st.session_state.get("landslide_stats", {})
    flood_zones = st.session_state.get("flood_zones", [])
    ls_zones = st.session_state.get("land_zones", [])
    wc_stats = st.session_state.get("wc_stats", {})
    pinn_flood = st.session_state.get("pinn_flood", {})
    pinn_land = st.session_state.get("pinn_landslide", {})
    disambig_stats = st.session_state.get("disambig_stats", {})
    
    # ─── Bouton de génération ──────────────────────────────
    if st.button("🔄 Generate SITREP", type="primary"):
        with st.spinner("Generating SITREP..."):
            # Créer le générateur
            generator = SITREPGenerator(event_name=st.session_state.get("event_name", "MHIA-Algiers"))
            
            # Générer le rapport
            report = generator.generate(
                flood_stats=flood_stats,
                ls_stats=ls_stats,
                flood_zones=flood_zones,
                ls_zones=ls_zones,
                wc_stats=wc_stats,
                pinn_flood=pinn_flood,
                pinn_land=pinn_land,
                disambig_stats=disambig_stats,
            )
            
            # Sauvegarder
            st.session_state["sitrep_report"] = report
            
            # Exporter en JSON
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"outputs/sitreps/sitrep_{timestamp}.json"
            generator.to_json(report, filename)
            
            st.success(f"✅ SITREP généré et sauvegardé dans {filename}")
    
    # ─── Affichage du rapport ──────────────────────────────
    report = st.session_state.get("sitrep_report")
    
    if report:
        # Afficher en Markdown
        generator = SITREPGenerator()
        md = generator.to_markdown(report)
        st.markdown(md)
        
        # Bouton de téléchargement JSON
        json_str = json.dumps(report, indent=2, ensure_ascii=False)
        st.download_button(
            label="📥 Download SITREP (JSON)",
            data=json_str,
            file_name=f"sitrep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )
    
    else:
        st.info("Cliquez sur 'Generate SITREP' pour créer un rapport")