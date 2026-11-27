import streamlit as st
from src.config.model_card import FLOOD_ECE


def _row(label, val):
    st.markdown(
        f'<div class="cr-row"><span class="cr-l">{label}</span>'
        f'<span style="font-family:var(--mono);font-size:10px;font-weight:600;color:var(--text);">{val}</span></div>',
        unsafe_allow_html=True,
    )


def _mark(ok):
    return "✓" if ok else "✗"


def render_coupling():
    """
    Indicateurs PINN (indicatifs) et critères de la règle de type d'événement.
    N'affiche rien si aucune simulation PINN n'a pu être calculée (zone et MNT requis).
    """
    pf = st.session_state.get("pinn_flood")
    pl = st.session_state.get("pinn_landslide")
    stats = st.session_state.get("flood_stats") or {}
    lst = st.session_state.get("landslide_stats") or {}
    if not pf and not pl:
        return

    st.markdown(
        '<div class="zone-lbl"><span class="zone-num">05</span>Physics modules &amp; event criteria</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="padding:0 24px 16px;">', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<div style="font-family:var(--mono);font-size:9px;color:var(--dim);text-transform:uppercase;'
                        'letter-spacing:.1em;margin-bottom:12px;">Physics modules (scenario-based, verified against analytic solutions)</div>',
                        unsafe_allow_html=True)
            if pf:
                _row("Kinematic-wave depth (max)", f"{pf.get('max_height_m')} m (rain {pf.get('rain_mmh')} mm/h, t = {int(pf.get('t_peak_s', 3600)//60)} min)")
                _row("Velocity max", f"{pf.get('max_velocity_ms')} m/s")
                _row("Computed at", f"x={pf.get('x_center_m')} · y={pf.get('y_center_m')} m")
            else:
                _row("Kinematic wave", "non calculé")
            if pl:
                _row("Consolidation · FS (median)", pl.get("fs"))
                _row("Stability", pl.get("stability", "—"))
                _row("Pore pressure", f"{pl.get('pore_pressure_kpa')} kPa")
            else:
                _row("Consolidation", "non calculé")

    with c2:
        with st.container(border=True):
            st.markdown('<div style="font-family:var(--mono);font-size:9px;color:var(--dim);text-transform:uppercase;'
                        'letter-spacing:.1em;margin-bottom:12px;">Event-type rule (segmentation) and physical corroboration</div>',
                        unsafe_allow_html=True)
            fpx, fpm = stats.get("flooded_pixels", 0), stats.get("max_probability", 0)
            lpx, lpm = lst.get("landslide_pixels", 0), lst.get("max_probability", 0)
            fh = pf.get("max_height_m") if pf else None
            fs = pl.get("fs") if pl else None
            _row("Flood · max prob > 0.6", f"{_mark(fpm > 0.6)} ({fpm:.3f})")
            _row("Flood · pixels > 1 000", f"{_mark(fpx > 1000)} ({fpx:,})")
            _row("Flood · scenario depth > 0.03 m (corroboration)", "n/a" if fh is None else f"{_mark(fh > 0.03)} ({fh})")
            _row("Landslide · max prob > 0.6", f"{_mark(lpm > 0.6)} ({lpm:.3f})")
            _row("Landslide · pixels > 200", f"{_mark(lpx > 200)} ({lpx:,})")
            _row("Landslide · FS < 1.5 (corroboration)", "n/a" if fs is None else f"{_mark(fs < 1.5)} ({fs})")
            _row("Rule", "hazard confirmed if max prob > 0.6 and pixel count above threshold; PINN corroborates, does not decide; not evaluated on reference events")
            _row("ECE flood (test set)", f"{FLOOD_ECE}")

    st.markdown('</div>', unsafe_allow_html=True)