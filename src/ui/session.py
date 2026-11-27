"""
Initialisation du session state Streamlit.
Copié exactement depuis appi.py — dictionnaire _D complet.
"""
import streamlit as st
import numpy as np


DEFAULTS = {
    'flood_done': False, 'landslide_done': False,
    'vlm_result': None, 'pinn_flood': None, 'pinn_landslide': None,
    'prob_map': None, 'flood_map': None, 'flood_stats': None, 'rgb': None,
    'landslide_prob': None, 'landslide_map': None, 'landslide_stats': None,
    'disambig_stats': None, 'pipeline_step': 0, 'wc_stats': None,
    'flood_zones': [], 'land_zones': [],
    '_lmap_real': np.zeros((4442, 3583), dtype=np.uint8),
    'event_name': 'Algiers · Oct 2021',
    'study_zone': 'flood',
    'has_results': False,
    'custom_ready': False,
    'custom_name': 'Custom event',
    'file_errors': {},
    'preprocess_status': 'idle',
    'vlm_mode_sel': 'fallback',
    '_last_pdf_path': None,
    '_show_history': False,
    '_show_eval': False,
    '_land_ckpt_used': 'checkpoints/best_segformer_22ch.pth',
    'cascade_event_type': 'flash_flood',
}


def init_session():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_session():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
