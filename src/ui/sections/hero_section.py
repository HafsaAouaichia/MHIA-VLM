"""Section hero — identique appi.py."""
import streamlit as st


def render_hero():
    st.markdown("""
<div class="hero">
  <div class="hero-badge">
    <span class="ts-dot"></span>
    ESI-SBA
    <span class="ts-dot"></span>
    ASAL
    <span class="ts-dot"></span>
  </div>
  <div class="hero-title">
    Multi-Hazard <span class="accent">Impact Assessment</span>
  </div>
  <div class="hero-sub">
    Detection <span class="hero-sep">·</span>
    Physics PINN <span class="hero-sep">·</span>
    Disambiguation <span class="hero-sep">·</span>
    VLM SITREP
  </div>
</div>
""", unsafe_allow_html=True)
