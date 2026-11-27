"""
Fonctions utilitaires — extraites exactement depuis appi.py.
"""
import time
import re
import json
import streamlit as st


# ─── Couleurs priorité ───────────────────────────────────────────────────────
def pri_color(p):
    return {
        "CRITIQUE": "#ef4444",
        "ÉLEVÉ":    "#f59e0b",
        "MODÉRÉ":   "#3b82f6",
        "FAIBLE":   "#22c55e",
    }.get(p, "#3b82f6")


def badge(pri):
    cls = {
        "CRITIQUE": "b-crit",
        "ÉLEVÉ":    "b-high",
        "MODÉRÉ":   "b-mod",
        "FAIBLE":   "b-low",
    }.get(pri, "b-mod")
    return f'<span class="badge {cls}">{pri}</span>'


# ─── Coupling VLM-PINN ───────────────────────────────────────────────────────
def coupling(vlm_conf, pinn_h):
    D = min(
        abs(vlm_conf - pinn_h / 2) / max(vlm_conf, pinn_h / 2, 0.001),
        1.0,
    )
    return {
        "D":       round(D, 3),
        "final":   round(0.6 * vlm_conf + 0.4 * (1 - D), 3),
        "trigger": D > 0.3,
    }


# ─── Nom d'événement automatique ─────────────────────────────────────────────
def auto_event_name(sz, vlm=None, fs=None, ls=None):
    """Nom d'analyse sans date : la date de l'evenement n'est pas connue du systeme."""
    if vlm:
        et = vlm.get("event_type", "")
        if "no_confirmed" in et:
            return "Aucun événement confirmé"
        if "compound" in et:
            return "Compound Hazard"
        if "landslide" in et:
            lp = (ls or {}).get("landslide_percentage", 0)
            return f"Landslide Event · {lp:.2f}%"
        fp = (fs or {}).get("flood_percentage", 0)
        return f"Flash Flood · {fp:.4f}%"
    return "Flood analysis" if sz == "flood" else "Landslide analysis"


# ─── Source courante ─────────────────────────────────────────────────────────
def current_source_key():
    if st.session_state.get("custom_ready"):
        return "custom"
    return st.session_state.get("study_zone", "flood")


# ─── Actions recommandées ────────────────────────────────────────────────────
QUADRANT_LABELS = {
    "nord_ouest_cote":      "quadrant nord-ouest de la scène",
    "nord_est_cote":        "quadrant nord-est de la scène",
    "sud_ouest_tell_atlas": "quadrant sud-ouest de la scène",
    "sud_est_tell_atlas":   "quadrant sud-est de la scène",
}


def quadrant_label(key):
    """Nom lisible d'un quadrant de la scène (les cles historiques ne designent pas de lieu)."""
    return QUADRANT_LABELS.get(key, str(key).replace("_", " "))


def build_recommended_actions(event_type, fzones, lzones):
    """Actions suggerees, construites a partir des zones geocodees de CETTE scene (aucun nom de lieu fixe)."""
    flood_zone = fzones[0].get("display_name") if fzones else None
    land_zone = lzones[0].get("display_name") if lzones else None
    actions = []
    if event_type in ("flash_flood", "compound_hazard"):
        actions.append(f"Inspect drainage and roads near {flood_zone}" if flood_zone
                       else "Inspect drainage and roads in the detected flood area")
        actions.append("Maintain flood watch on low-lying corridors")
    if event_type in ("landslide", "compound_hazard"):
        actions.append(f"Inspect slope instability near {land_zone}" if land_zone
                       else "Inspect slope instability in the detected landslide area")
        actions.append("Restrict access below unstable slopes until field validation")
    return actions[:3] if actions else ["Review model outputs before field deployment"]


# ─── Validation raster ───────────────────────────────────────────────────────
def validate_raster(f, kind):
    try:
        import rasterio.io
        f.seek(0)
        data = f.read()
        f.seek(0)
        with rasterio.io.MemoryFile(data) as mf:
            with mf.open() as src:
                n, h, w = src.count, src.height, src.width
                if h < 10 or w < 10:
                    return False, "Image trop petite"
                if kind == "sar"     and n > 4:
                    return False, f"{n} bandes — attendu SAR ≤4"
                if kind == "optical" and n < 3:
                    return False, f"{n} bande(s) — attendu optique ≥3"
                if kind == "dem"     and n != 1:
                    return False, f"{n} bandes — DEM = 1 bande"
        return True, "OK"
    except Exception as e:
        return False, f"Illisible: {str(e)[:50]}"


# ─── Confiance SAR-only landslide ────────────────────────────────────────────
def get_landslide_confidence_sar_only(base_conf: float) -> dict:
    adjusted = base_conf * 0.55
    if adjusted < 0.40:
        tier = "AMBIGU"
    elif adjusted < 0.60:
        tier = "LOW_CONFIDENCE"
    else:
        tier = "MODERATE"
    return {
        "confidence":        round(adjusted, 3),
        "modality_flag":     "SAR_ONLY",
        "uncertainty_class": "ALEATORIC",
        "tier":              tier,
        "evidence_against": (
            "Signature SAR ambiguë pour glissements : "
            "le signal peut être positif ou négatif selon "
            "le matériau (Tell Atlas, sols argileux). "
            "Vérification terrain recommandée."
        ),
        "recommended_action": "FIELD_VERIFICATION_REQUIRED",
    }


# ─── Clean JSON depuis sortie VLM ────────────────────────────────────────────
def clean_vlm_output(r: str) -> str:
    r = re.sub(r'```json\s*', '', r)
    r = re.sub(r'```\s*', '', r)
    r = re.sub(r',\s*}', '}', r)
    r = re.sub(r',\s*]', ']', r)
    if 'assistant\n' in r:
        r = r.split('assistant\n')[-1]
    return r.strip()


# ─── Enrich SITREP payload ───────────────────────────────────────────────────
def enrich_sitrep_payload(res, event_name, stats, lst, pf, pl, ds):
    payload = dict(res or {})
    flood = payload.get("flood", {})
    land  = payload.get("landslide", {})
    payload["event_context"] = {
        "event_name":       event_name,
        "analysis_time_utc": time.strftime("%Y-%m-%d %H:%M UTC"),
        "source": (
            "custom_upload" if st.session_state.get("custom_ready")
            else st.session_state.get("study_zone", "preloaded")
        ),
        "models_run": [
            "flood_segformer", "landslide_segformer",
            "flood_pinn", "landslide_pinn",
            "multi_hazard_disambiguation",
        ],
        "flood_summary": {
            "detected":        bool(flood.get("detected")),
            "pixels":          int((stats or {}).get("flooded_pixels", 0)),
            "coverage_pct":    round((stats or {}).get("flood_percentage", 0), 4),
            "max_probability": round((stats or {}).get("max_probability", 0), 3),
            "zones": [
                z.get("display_name", "—")
                for z in st.session_state.get("flood_zones", [])[:6]
            ],
        },
        "landslide_summary": {
            "detected":        bool(land.get("detected")),
            "pixels":          int((lst or {}).get("landslide_pixels", 0)),
            "coverage_pct":    round((lst or {}).get("landslide_percentage", 0), 4),
            "max_probability": round((lst or {}).get("max_probability", 0), 3),
            "zones": [
                z.get("display_name", "—")
                for z in st.session_state.get("land_zones", [])[:6]
            ],
        },
        "physics": {
            "flood_h_max_m":      pf.get("max_height_m", "—") if pf else "—",
            "landslide_fs":       pl.get("fs", "—") if pl else "—",
            "pore_pressure_kpa":  pl.get("pore_pressure_kpa", "—") if pl else "—",
        },
        "disambiguation": ds or {},
    }
    return payload


# ─── Normalize VLM result ────────────────────────────────────────────────────
def normalize_vlm_result(res, stats, lst):
    res = dict(res or {})

    cascade_et = st.session_state.get("cascade_event_type") or res.get("event_type") or "no_confirmed_event"
    res["event_type"] = cascade_et

    fp  = (stats or {}).get("flood_percentage", 0)
    lp  = (lst   or {}).get("landslide_percentage", 0)
    lmp = (lst   or {}).get("max_probability", 0)
    land_signal = (lst or {}).get("landslide_pixels", 0) >= 50

    res.setdefault("flood", {})
    res.setdefault("landslide", {})
    res["landslide"]["detected"] = bool(land_signal)

    if res["event_type"] in ("flash_flood", "no_confirmed_event"):
        res["landslide"]["detected"] = False
        _lx = (lst or {}).get("landslide_pixels", 0)
        res["landslide"]["key_findings"] = [
            (f"{_lx:,} landslide pixels (max prob {lmp:.3f}) do not meet the confirmation criteria "
             "of the event rule: not confirmed, to be checked in the field")
            if _lx > 0 else "No landslide pixels retained"
        ]
        res["landslide"]["recommended_actions"] = []

    if land_signal and not res["landslide"].get("affected_zones"):
        lz = st.session_state.get("land_zones", [])
        res["landslide"]["affected_zones"] = (
            [z.get("display_name", "—") for z in lz[:3]]
            or ["—"]
        )

    if fp > 0.001 and not res["flood"].get("affected_zones"):
        fz = st.session_state.get("flood_zones", [])
        res["flood"]["affected_zones"] = (
            [z.get("display_name", "—") for z in fz[:3]] or ["—"]
        )

    if fp <= 0.001 and not land_signal:
        res["flood"]["recommended_actions"] = [
            "Aucune détection dans la fenêtre d'étude : aucune action déclenchée. "
            "Vérifier les données d'entrée avant toute conclusion."]
        res["landslide"]["recommended_actions"] = []
        return res

    et = res.get("event_type", "no_confirmed_event")
    if et == "no_confirmed_event":
        res["flood"]["recommended_actions"] = [
            "Aucun aléa confirmé par la règle (§5) : vérifier les candidats détectés avant toute action."]
        res["landslide"]["recommended_actions"] = []
        return res
    actions = build_recommended_actions(
        et,
        st.session_state.get("flood_zones", []),
        st.session_state.get("land_zones", []),
    )

    if et == "flash_flood":
        res["flood"]["recommended_actions"]     = actions
        res["landslide"]["recommended_actions"] = []
    elif et == "landslide":
        res["flood"]["recommended_actions"]     = []
        res["landslide"]["recommended_actions"] = actions
    elif et == "compound_hazard":
        res["flood"]["recommended_actions"] = [
            a for a in actions
            if any(k in a.lower() for k in ("drainage", "flood", "low-lying", "roads"))
        ] or actions[:1]
        res["landslide"]["recommended_actions"] = [
            a for a in actions
            if any(k in a.lower() for k in ("slope", "instability", "access", "restrict"))
        ] or actions[:1]
    else:
        res["flood"]["recommended_actions"]     = actions
        res["landslide"]["recommended_actions"] = []

    return res