"""
metrics_section.py
Section d'affichage des métriques de performance
"""
import streamlit as st
import numpy as np

from src.metrics.performance import compute_all_metrics, format_metrics_for_report


def render_metrics_section():
    """Affiche les métriques de performance"""
    st.markdown("## 📊 Performance Metrics")
    
    # Vérifier que les résultats sont disponibles
    if not st.session_state.get("has_results", False):
        st.info("🔍 Lancez d'abord le pipeline pour voir les métriques")
        return
    
    flood_stats = st.session_state.get("flood_stats", {})
    ls_stats = st.session_state.get("landslide_stats", {})
    flood_mask = st.session_state.get("flood_map")
    ls_mask = st.session_state.get("landslide_map")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🌊 Flood")
        
        if flood_mask is not None:
            metrics = compute_all_metrics(flood_mask)
            
            st.metric("Pixels détectés", f"{metrics['pixels_detected']:,}")
            st.metric("Ratio détection", f"{metrics['detection_ratio']:.2f}%")
            
            if "prob_max" in metrics:
                st.metric("Probabilité max", f"{metrics['prob_max']:.4f}")
                st.metric("Probabilité moyenne", f"{metrics['prob_mean']:.4f}")
            
            if "iou" in metrics:
                st.metric("IoU", f"{metrics['iou']:.4f}")
                st.metric("F1", f"{metrics['f1']:.4f}")
                st.metric("AUC", f"{metrics.get('auc', 0):.4f}")
        else:
            st.info("Pas de masque flood disponible")
    
    with col2:
        st.markdown("### ⛰️ Landslide")
        
        if ls_mask is not None:
            metrics = compute_all_metrics(ls_mask)
            
            st.metric("Pixels détectés", f"{metrics['pixels_detected']:,}")
            st.metric("Ratio détection", f"{metrics['detection_ratio']:.4f}%")
            
            if "prob_max" in metrics:
                st.metric("Probabilité max", f"{metrics['prob_max']:.4f}")
                st.metric("Probabilité moyenne", f"{metrics['prob_mean']:.4f}")
            
            if "iou" in metrics:
                st.metric("IoU", f"{metrics['iou']:.4f}")
                st.metric("F1", f"{metrics['f1']:.4f}")
                st.metric("AUC", f"{metrics.get('auc', 0):.4f}")
        else:
            st.info("Pas de masque landslide disponible")