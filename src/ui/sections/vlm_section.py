"""
Section VLM — sélecteur mode, bouton Generate, affichage SITREP, téléchargements.
Exactement depuis appi.py.
"""
import os
import json
import time

import streamlit as st
from src.config.model_card import FLOOD_ECE

from src.utils.helpers   import (
    auto_event_name, enrich_sitrep_payload, normalize_vlm_result,
)
from src.vlm.sitrep      import call_vlm, fallback_vlm
from src.models.loaders  import get_qwen_ft, get_qwen_zs


VLM_MODES = {
    "Local rules":          "fallback",
    "Qwen2-VL LoRA":       "opt_a",
    "Q-Former + LLM":      "opt_b",
    "Qwen2-VL zero-shot":  "opt_c",
}


def render_vlm_section():
    stats = st.session_state.flood_stats
    lst   = st.session_state.landslide_stats
    pf    = st.session_state.pinn_flood
    pl    = st.session_state.pinn_landslide
    ds    = st.session_state.disambig_stats
    vlm   = st.session_state.vlm_result
    sz    = st.session_state.study_zone

    en_auto = auto_event_name(sz, vlm, stats, lst)
    st.session_state["event_name"] = en_auto

    st.markdown(
        '<div class="zone-lbl">'
        '<span class="zone-num" style="background:rgba(168,85,247,.1);'
        'color:#a855f7;border-color:rgba(168,85,247,.25);">VLM</span>'
        " Situation report — "
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

    # ── Mode selector + Generate button ──────────────────────────────────────
    current_label = next(
        (lb for lb, key in VLM_MODES.items()
         if key == st.session_state.get("vlm_mode_sel", "fallback")),
        "Local rules",
    )

    vc_modes, vc5 = st.columns([1.2, 0.8], gap="small")

    with vc_modes:
        _, c2, _ = st.columns([1, 2, 1])
        with c2:
            chosen_label = st.selectbox(
                "Mode VLM",
                list(VLM_MODES.keys()),
                index=list(VLM_MODES.keys()).index(current_label),
                key="vlm_mode_select",
            )
    st.session_state["vlm_mode_sel"] = VLM_MODES[chosen_label]

    with vc5:
        st.markdown('<div class="vlm-generate">', unsafe_allow_html=True)
        gen_btn = st.button(
            "⚡ Generate\nSITREP",
            key="btn_vlm_gen",
            use_container_width=True,
            type="primary",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div style="height:4px;"></div>', unsafe_allow_html=True)

    # ── Generate logic ────────────────────────────────────────────────────────
    if gen_btn:
        mode     = st.session_state.get("vlm_mode_sel", "fallback")
        img_path = "outputs/algiers/algiers_flood_result_v2.png"
        res      = None

        with st.spinner(f"🤖 VLM inference ({mode})…"):
            if mode == "opt_a":
                res, _ = call_vlm(*get_qwen_ft(), stats, img_path, "Qwen2-VL LoRA")
            elif mode == "opt_c":
                res, _ = call_vlm(*get_qwen_zs(), stats, img_path, "Qwen2-VL zero-shot", adapter=False)
            elif mode == "opt_b":
                res = fallback_vlm(stats)
                res["vlm_mode"] = "Q-Former+LLM (fallback)"
            if res is None:
                res = fallback_vlm(stats)

            res     = normalize_vlm_result(res, stats, lst)
            en_pdf  = auto_event_name(sz, res, stats, lst)
            st.session_state["event_name"] = en_pdf
            res     = enrich_sitrep_payload(res, en_pdf, stats, lst, pf, pl, ds)
            st.session_state["vlm_result"] = res

            # PDF + history
            try:
                from src.report.pdf_export          import generate_pdf
                from src.history.analysis_history   import save_analysis

                pdf_path = generate_pdf(
                    flood_stats=stats,
                    flood_prob_map=st.session_state.get("prob_map"),
                    flood_map=st.session_state.get("flood_map"),
                    rgb=st.session_state.get("rgb"),
                    pinn_flood=pf, pinn_landslide=pl,
                    vlm_result=res, event_name=en_pdf,
                )
                save_analysis(
                    event_name=en_pdf, flood_stats=stats,
                    pinn_flood=pf, pinn_landslide=pl,
                    vlm_result=res, pdf_path=pdf_path,
                )
                st.session_state["_last_pdf_path"] = pdf_path
            except Exception as e_pdf:
                print(f"PDF/history error: {e_pdf}")
                st.session_state["_last_pdf_path"] = None

        st.rerun()

    # ── Display SITREP ────────────────────────────────────────────────────────
    if vlm:
        _render_sitrep_display(vlm, stats, lst, pf, pl, ds, en_auto, sz)
    else:
        st.markdown(
            '<div style="margin:0 24px;background:var(--bg0);'
            "border:1px solid var(--border);border-top:none;"
            "border-radius:0 0 12px 12px;padding:24px;text-align:center;\">"
            '<div style="font-family:var(--mono);font-size:14px;color:var(--dim2);">'
            "⚡ Choisissez un mode VLM ci-dessus et cliquez "
            '<span style="font-weight:600;">Generate SITREP</span>'
            "</div></div>",
            unsafe_allow_html=True,
        )


def _render_sitrep_display(vlm, stats, lst, pf, pl, ds, en, sz):
    et_v   = vlm.get("event_type", "—")
    sev_v  = vlm.get("severity",   "—")
    cs_v   = vlm.get("confidence_score", 0)
    mode_v = vlm.get("vlm_mode", "—")
    t_v    = vlm.get("inference_time_s", 0)
    etc_v  = {
        "compound_hazard": "#f59e0b",
        "flash_flood":     "#3b82f6",
        "landslide":       "#f97316",
        "no_confirmed_event": "#6b7280",
    }.get(et_v, "#3b82f6")

    # Status strip
    st.markdown(
        f'<div style="margin:0 24px;background:var(--bg0);'
        f"border:1px solid var(--border);border-top:none;"
        f"padding:10px 20px;display:flex;align-items:center;gap:20px;flex-wrap:wrap;\">"
        f'<div><div style="font-family:var(--mono);font-size:8px;color:var(--dim);'
        f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:2px;">Event type</div>'
        f'<div style="font-family:var(--mono);font-size:12px;font-weight:700;color:{etc_v};">'
        f'{et_v.upper().replace("_"," ")}</div></div>'
        f'<div><div style="font-family:var(--mono);font-size:8px;color:var(--dim);'
        f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:2px;">Severity</div>'
        f'<div style="font-family:var(--mono);font-size:12px;font-weight:700;color:var(--text);">'
        f"{sev_v.upper()}</div></div>"
        f'<div><div style="font-family:var(--mono);font-size:8px;color:var(--dim);'
        f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:2px;">Confidence</div>'
        f'<div style="font-family:var(--mono);font-size:12px;font-weight:700;color:var(--ok);">'
        f"{cs_v:.3f}</div></div>"
        f'<div><div style="font-family:var(--mono);font-size:8px;color:var(--dim);'
        f'text-transform:uppercase;letter-spacing:.06em;margin-bottom:2px;">Mode</div>'
        f'<div style="font-family:var(--mono);font-size:11px;color:var(--text);">'
        f"{mode_v[:28]}</div></div>"
        f'<div style="margin-left:auto;">'
        f'<span style="font-family:var(--mono);font-size:9px;color:var(--ok);'
        f"padding:4px 12px;background:rgba(34,197,94,.08);"
        f'border:1px solid rgba(34,197,94,.2);border-radius:4px;">'
        f"✓ Rapport généré · {t_v}s</span></div></div>",
        unsafe_allow_html=True,
    )

    # SITREP grid
    fld = vlm.get("flood",     {})
    lnd = vlm.get("landslide", {})

    action_items = []
    for i, a in enumerate(fld.get("recommended_actions", [])[:2]):
        if a and a != "No action required":
            cls = "ap-crit" if i == 0 else "ap-warn"
            action_items.append(f'<div class="action-pill {cls}">● {a}</div>')
    if lnd.get("detected"):
        for a in lnd.get("recommended_actions", [])[:2]:
            if a and a != "No action required":
                action_items.append(f'<div class="action-pill ap-warn">● {a}</div>')
    action_html = (
        "".join(action_items)
        or '<div class="action-pill ap-warn">● Review model outputs before field deployment</div>'
    )

    st.markdown(
        f'<div style="margin:0 24px;background:var(--bg1);'
        f"border:1px solid var(--border);border-top:none;\">"
        f'<div class="sitrep-grid">'

        # Flood
        f'<div class="sitrep-col">'
        f'<div class="sitrep-col-title">🌊 Flood assessment</div>'
        f'<div class="sitrep-row"><span class="sr-k">Detected</span>'
        f'<span style="color:{"#3b82f6" if fld.get("detected") else "var(--dim)"};">'
        f'{str(fld.get("detected","—")).lower()}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Pixels</span>'
        f'<span style="color:var(--text);">{fld.get("flooded_pixels",0):,}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Coverage</span>'
        f'<span style="color:var(--text);">{fld.get("flood_percentage",0):.4f}%</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Max prob</span>'
        f'<span style="color:var(--text);">{fld.get("max_probability",0):.3f}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">h_max PINN</span>'
        f'<span style="color:var(--ok);">{pf.get("max_height_m","—") if pf else "—"} m</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Priority zone</span>'
        f'<span style="color:#3b82f6;">'
        f'{fld.get("affected_zones",["—"])[0] if fld.get("affected_zones") else "—"}'
        f"</span></div></div>"

        # Landslide
        f'<div class="sitrep-col">'
        f'<div class="sitrep-col-title">⛰️ Landslide assessment</div>'
        f'<div class="sitrep-row"><span class="sr-k">Detected</span>'
        f'<span style="color:{"#f97316" if lnd.get("detected") else "var(--dim)"};">'
        f'{str(lnd.get("detected","—")).lower()}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Pixels</span>'
        f'<span style="color:var(--text);">{lnd.get("landslide_pixels",0):,}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Coverage</span>'
        f'<span style="color:var(--text);">{lnd.get("landslide_percentage",0):.4f}%</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Max prob</span>'
        f'<span style="color:var(--text);">{lnd.get("max_probability",0):.3f}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">FS (PINN)</span>'
        f'<span style="color:var(--ok);">{pl.get("fs","—") if pl else "—"}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Priority zone</span>'
        f'<span style="color:#f97316;">'
        f'{lnd.get("affected_zones",["—"])[0] if lnd.get("affected_zones") else "—"}'
        f"</span></div></div>"

        # Physics
        f'<div class="sitrep-col">'
        f'<div class="sitrep-col-title">📊 Physics &amp; Confidence</div>'
        f'<div class="sitrep-row"><span class="sr-k">Confidence score</span>'
        f'<span style="color:var(--ok);">{vlm.get("confidence_score",0):.3f}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Manning n</span>'
        f'<span style="color:var(--text);">{pf.get("manning_n","—") if pf else "—"}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Pore pressure</span>'
        f'<span style="color:var(--text);">{pl.get("pore_pressure_kpa","—") if pl else "—"} kPa</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">Disambig overlap</span>'
        f'<span style="color:var(--text);">'
        f'{ds["slope_twi"]["ambiguous_px"] if ds else "—"} px</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">WorldCover</span>'
        f'<span style="color:var(--text);">'
        f'{"applied" if st.session_state.get("wc_stats") else "N/A"}</span></div>'
        f'<div class="sitrep-row"><span class="sr-k">ECE flood</span>'
        f'<span style="color:var(--text);">{FLOOD_ECE}</span></div>'
        f"</div></div>"
        f'<div class="actions-row">{action_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Downloads
    st.markdown(
        '<div style="margin:0 24px;background:var(--bg1);'
        "border:1px solid var(--border);border-top:none;"
        'border-radius:0 0 12px 12px;padding:14px 20px;">',
        unsafe_allow_html=True,
    )
    _, dl1, dl2, _ = st.columns([1, 1.2, 1.2, 1])

    with dl1:
        st.download_button(
            "📥 Download JSON SITREP",
            data=json.dumps(vlm, indent=2, ensure_ascii=False),
            file_name="sitrep.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        pdf_path = st.session_state.get("_last_pdf_path")
        if pdf_path and os.path.exists(pdf_path):
            with open(pdf_path, "rb") as f:
                st.download_button(
                    "📥 Download PDF Report",
                    data=f.read(),
                    file_name="mhia_sitrep.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="dl_pdf_v",
                )
        else:
            if st.button("📄 Generate PDF", use_container_width=True, key="pdf_alt"):
                from src.report.pdf_export        import generate_pdf
                from src.history.analysis_history import save_analysis

                with st.spinner("Generating PDF…"):
                    vlm_pdf = enrich_sitrep_payload(vlm, en, stats, lst, pf, pl, ds)
                    pp = generate_pdf(
                        flood_stats=stats,
                        flood_prob_map=st.session_state.get("prob_map"),
                        flood_map=st.session_state.get("flood_map"),
                        rgb=st.session_state.get("rgb"),
                        pinn_flood=pf, pinn_landslide=pl,
                        vlm_result=vlm_pdf, event_name=en,
                    )
                    save_analysis(
                        event_name=en, flood_stats=stats,
                        pinn_flood=pf, pinn_landslide=pl,
                        vlm_result=vlm_pdf, pdf_path=pp,
                    )
                    st.session_state["_last_pdf_path"] = pp
                with open(pp, "rb") as f:
                    st.download_button(
                        "📥 Download PDF", f.read(),
                        "mhia_sitrep.pdf", "application/pdf",
                        use_container_width=True, key="dl_pdf_alt",
                    )

    st.markdown("</div>", unsafe_allow_html=True)
