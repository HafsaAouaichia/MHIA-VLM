"""
Section résultats — banner, tiles métriques, carte Folium,
zones prioritaires géocodées, strip disambiguation.
"""
import os
import time

import streamlit as st

from src.utils.helpers import pri_color, badge


def render_results_section():
    stats = st.session_state.flood_stats
    pf    = st.session_state.pinn_flood
    pl    = st.session_state.pinn_landslide
    vlm   = st.session_state.vlm_result
    ds    = st.session_state.disambig_stats
    fz    = st.session_state.get("flood_zones", [])
    lz    = st.session_state.get("land_zones",  [])
    lst   = st.session_state.landslide_stats
    sz    = st.session_state.study_zone
    en    = st.session_state.get("event_name", "")

    # ── Event banner ─────────────────────────────────────────────────────────
    if vlm:
        et  = vlm.get("event_type", "")
        sev = vlm.get("severity", "")
        etc = {
            "compound_hazard": "#f59e0b",
            "flash_flood":     "#3b82f6",
            "landslide":       "#f97316",
        }.get(et, "#3b82f6")
        st.markdown(
            f'<div style="margin:12px 24px;padding:10px 18px;border-radius:6px;'
            f"border-left:3px solid {etc};background:{etc}0d;"
            f"display:flex;align-items:center;gap:14px;"
            f'font-family:var(--mono);font-size:11px;color:{etc};">'
            f'<span style="font-weight:700;font-size:13px;">{et.upper().replace("_"," ")}</span>'
            f'<span style="opacity:.4;">·</span><span style="color:var(--text);">{en}</span>'
            f'<span style="opacity:.4;">·</span><span>Severity: {sev}</span>'
            f'<span style="opacity:.4;">·</span>'
            f'<span style="color:var(--dim);">{time.strftime("%H:%M UTC")}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        # Banner minimal basé sur les stats même sans VLM
        fp_pc = stats["flood_percentage"] if stats else 0
        ls_px = lst["landslide_pixels"]   if lst   else 0
        ev_label = (
            "COMPOUND HAZARD" if ls_px > 500 and fp_pc > 1
            else "FLASH FLOOD" if fp_pc > 0.5
            else "LANDSLIDE"   if ls_px > 500
            else "ANALYSIS"
        )
        ev_col = "#f59e0b" if "COMPOUND" in ev_label else "#3b82f6" if "FLOOD" in ev_label else "#f97316"
        st.markdown(
            f'<div style="margin:12px 24px;padding:10px 18px;border-radius:6px;'
            f"border-left:3px solid {ev_col};background:{ev_col}0d;"
            f"display:flex;align-items:center;gap:14px;"
            f'font-family:var(--mono);font-size:11px;color:{ev_col};">'
            f'<span style="font-weight:700;font-size:13px;">{ev_label}</span>'
            f'<span style="opacity:.4;">·</span><span style="color:var(--text);">{en}</span>'
            f'<span style="opacity:.4;">·</span>'
            f'<span style="color:var(--dim);">{time.strftime("%d %b %Y")}·{time.strftime("%H:%M UTC")}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # ── Zone 02 : tiles + carte ───────────────────────────────────────────────
    st.markdown(
        '<div class="zone-lbl"><span class="zone-num">02</span>'
        "Detection summary &amp; Hazard map</div>",
        unsafe_allow_html=True,
    )

    col_left, col_map = st.columns([1.15, 2.2], gap="medium")

    with col_left:
        _render_metric_tiles(stats, lst, pf, pl, sz)

    with col_map:
        _render_map(sz, fz, lz)   # ← zones passées explicitement

    # ── Zone 03 : priority zones ──────────────────────────────────────────────
    st.markdown(
        '<div class="zone-lbl"><span class="zone-num">03</span>'
        "Priority zones — geocoded</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div style="padding:0 24px;">', unsafe_allow_html=True)

    pz1, pz2 = st.columns(2, gap="medium")
    ckpt_used  = st.session_state.get("_land_ckpt_used", "?")
    event_type = st.session_state.get("cascade_event_type", "flash_flood")
    show_ls_zones = event_type in ["landslide", "compound_hazard"]

    zones_to_display = [
        (pz1, fz, "🌊 Flood zones",
         "SegFormer-B2 · IoU test 0.753", "#3b82f6", "No flood zones detected"),
        (pz2, lz if show_ls_zones else [], "⛰️ Landslide zones",
         f"SegFormer-B2 · {ckpt_used}", "#f97316", "No landslide zones detected"),
    ]

    for col_z, zones, title, model_info, border_c, empty_msg in zones_to_display:
        with col_z:
            st.markdown(
                f'<div style="background:var(--bg1);border:1px solid var(--border);'
                f'border-radius:10px;overflow:hidden;">'
                f'<div style="padding:10px 14px;border-bottom:1px solid var(--border);'
                f"border-left:3px solid {border_c};"
                f'display:flex;align-items:center;justify-content:space-between;">'
                f'<span style="font-family:var(--sans);font-size:12px;font-weight:600;'
                f'color:var(--text);">{title}</span>'
                f'<span style="font-family:var(--mono);font-size:9px;'
                f'color:var(--dim);">{model_info}</span>'
                f"</div>"
                f'<div style="padding:4px 14px 10px;">',
                unsafe_allow_html=True,
            )
            if zones:
                for i, z in enumerate(zones):
                    pri = z.get("priority", "MODÉRÉ")
                    dn  = z.get("display_name") or ""
                    px  = z["pixels"]
                    lat = z["centroid_lat"]
                    lon = z["centroid_lon"]
                    adr = z.get("road", "")
                    if not dn or dn == "—":
                        dn = z.get("quartier") or f"Zone {i+1}"
                    pc = pri_color(pri)
                    st.markdown(
                        f'<div class="zone-row">'
                        f'<span class="zr-rank">#{i+1}</span>'
                        f'<div class="zr-dot" style="background:{pc};"></div>'
                        f'<span class="zr-name">{dn}</span>'
                        f'<span class="zr-meta">'
                        f'{px:,}px · {lat:.4f}°N'
                        f'{" · " + adr[:20] if adr else ""}'
                        f"</span>{badge(pri)}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f'<div style="font-family:var(--mono);font-size:10px;'
                    f'color:var(--dim2);padding:14px 0;text-align:center;">'
                    f"{empty_msg}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown("</div></div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Zone 04 : disambiguation strip ───────────────────────────────────────
    st.markdown(
        '<div class="zone-lbl"><span class="zone-num">04</span>'
        "Multi-hazard disambiguation — §3.6.3</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div style="padding:0 20px 8px;">', unsafe_allow_html=True)
    _render_disambig(ds)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Helpers privés ──────────────────────────────────────────────────────────

def _render_metric_tiles(stats, lst, pf, pl, sz):
    fp_px = stats["flooded_pixels"]     if stats else 0
    fp_pc = stats["flood_percentage"]   if stats else 0
    fp_mp = stats["max_probability"]    if stats else 0
    fp_km = stats["affected_area_km2"]  if stats else 0
    ls_px = lst["landslide_pixels"]     if lst   else 0
    ls_pc = lst["landslide_percentage"] if lst   else 0
    ls_mp = lst["max_probability"]      if lst   else 0
    h_max = pf["max_height_m"]          if pf    else "—"
    fs_v  = pl["fs"]                    if pl    else "—"
    pore  = pl["pore_pressure_kpa"]     if pl    else "—"

    tiles = [
        ("#3b82f6", "Flood pixels",  f"{fp_px:,}",   f"{fp_pc:.4f}%"),
        ("#3b82f6", "Flood area",    f"{fp_km} km²", f"prob {fp_mp:.3f}"),
        ("#f97316", "Landslide px",  f"{ls_px:,}",   f"{ls_pc:.4f}%"),
        ("#f97316", "LS prob max",   f"{ls_mp:.3f}", f"{round(ls_px*0.0001,2)} km²"),
        ("#22c55e", "PINN h_max",    f"{h_max} m",   "kinematic wave · 50 mm/h · 1 h"),
        ("#22c55e", "PINN FS",       f"{fs_v}",      f"p={pore} kPa"),
    ]
    for tc, lbl, val, sub in tiles:
        st.markdown(
            f'<div class="m-tile" style="border-left:3px solid {tc};margin-bottom:8px;">'
            f'<div class="m-tile-lbl">{lbl}</div>'
            f'<div class="m-tile-val">{val}</div>'
            f'<div class="m-tile-sub">{sub}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_map(sz, flood_zones=None, land_zones=None):
    """Carte Folium avec les zones réelles passées en paramètre."""
    flood_zones = flood_zones or []
    land_zones  = land_zones  or []

    try:
        from streamlit_folium import st_folium
        from src.map.interactive_map import build_map

        mc1, mc2 = st.columns(2)
        map_s = mc1.selectbox(
            "Basemap",
            ["OpenStreetMap", "Satellite", "Hybride"],
            key="map_bs",
            label_visibility="collapsed",
        )
        # Détermine event type pour la couche à afficher
        has_flood = len(flood_zones) > 0
        has_land  = len(land_zones)  > 0
        event     = "both" if (has_flood and has_land) else "landslide" if has_land else "flood"

        with st.spinner("Building map…"):
            m_obj = build_map(
                event               = event,
                flood_prob_map      = st.session_state.get("prob_map"),
                landslide_prob_map  = st.session_state.get("landslide_prob"),
                flood_stats         = st.session_state.flood_stats,
                landslide_stats     = st.session_state.landslide_stats,
                map_style           = map_s,
                show_hotspots       = False,   # supprimé
                show_prob_layer     = False,
                show_zones          = True,    # ← activé
                flood_zones         = flood_zones,
                land_zones          = land_zones,
            )

        md = st_folium(
            m_obj,
            width=None,
            height=460,
            returned_objects=["last_clicked"],
        )
        if md and md.get("last_clicked"):
            lat2 = md["last_clicked"]["lat"]
            lon2 = md["last_clicked"]["lng"]
            st.markdown(
                f'<div style="font-family:var(--mono);font-size:9px;'
                f'color:var(--dim);padding:4px 0;">'
                f"📍 {lat2:.4f}°N · {lon2:.4f}°E</div>",
                unsafe_allow_html=True,
            )

    except Exception as e:
        st.info(f"Map error: {e}")


def _render_disambig(ds):
    if not ds:
        st.markdown(
            '<div style="font-family:var(--mono);font-size:10px;'
            'color:var(--dim2);">Run analysis to see disambiguation.</div>',
            unsafe_allow_html=True,
        )
        return

    fin = ds.get("final", {})
    pn  = ds.get("pinn",  {})
    st_ = ds.get("slope_twi", {})
    lc  = ds.get("landcover", {})

    if lc.get("skipped"):
        wc_rows = (
            '<div class="ds-row"><span class="ds-k">WorldCover</span>'
            '<span style="color:var(--dim);">N/A</span></div>'
        )
    else:
        items   = [(k.replace("_", " ").title(), v)
                   for k, v in lc.items() if isinstance(v, int) and v > 0]
        wc_rows = "".join(
            f'<div class="ds-row"><span class="ds-k">{k}</span>'
            f'<span style="font-weight:600;">{v:,}</span></div>'
            for k, v in items[:3]
        )
        if not wc_rows:
            wc_rows = (
                '<div class="ds-row"><span class="ds-k">No conflicts</span>'
                '<span style="color:var(--ok);">✓</span></div>'
            )

    dec = pn.get("decision", "none needed").upper()
    dc  = {"COMPOUND": "#f59e0b", "FLOOD": "#3b82f6", "LANDSLIDE": "#f97316"}.get(
        dec, "#22c55e"
    )

    st.markdown(
        f'<div class="disambig-strip">'
        f'<div class="ds-cell">'
        f'<div class="ds-cell-lbl">Stage 1-2 · Slope+TWI</div>'
        f'<div class="ds-row"><span class="ds-k">Flood</span>'
        f'<span style="color:#3b82f6;font-weight:600;">{st_.get("flood_px",0):,}</span></div>'
        f'<div class="ds-row"><span class="ds-k">Landslide</span>'
        f'<span style="color:#f97316;font-weight:600;">{st_.get("land_px",0):,}</span></div>'
        f'<div class="ds-row"><span class="ds-k">Ambiguous</span>'
        f'<span style="color:#f59e0b;font-weight:600;">{st_.get("ambiguous_px",0):,}</span></div>'
        f"</div>"
        f'<div class="ds-cell">'
        f'<div class="ds-cell-lbl">Stage 3 · WorldCover</div>'
        f"{wc_rows}</div>"
        f'<div class="ds-cell">'
        f'<div class="ds-cell-lbl">Stage 4 · PINN arbiter</div>'
        f'<div class="ds-row"><span class="ds-k">Resolved</span>'
        f'<span style="color:var(--ok);font-weight:600;">{pn.get("resolved",0):,} px</span></div>'
        f'<div class="ds-row"><span class="ds-k">h_max</span>'
        f'<span style="color:#3b82f6;font-weight:600;">{pn.get("flood_h_max","—")} m</span></div>'
        f'<div class="ds-row"><span class="ds-k">Decision</span>'
        f'<span style="color:{dc};font-weight:600;">{dec}</span></div>'
        f"</div>"
        f'<div class="ds-cell">'
        f'<div class="ds-cell-lbl">Final result</div>'
        f'<div class="ds-row"><span class="ds-k">Flood</span>'
        f'<span style="color:#3b82f6;font-weight:600;">{fin.get("flood_px",0):,}</span></div>'
        f'<div class="ds-row"><span class="ds-k">Landslide</span>'
        f'<span style="color:#f97316;font-weight:600;">{fin.get("land_px",0):,}</span></div>'
        f'<div class="ds-row"><span class="ds-k">Ambiguous</span>'
        f'<span style="color:var(--ok);font-weight:600;">{fin.get("ambiguous_px",0)}</span></div>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

