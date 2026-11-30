"""
Génération SITREP VLM — call_vlm() et fallback_vlm().
Exactement depuis appi.py.
"""
import re
import json
import time

import torch
import streamlit as st
from PIL import Image
import numpy as np
from src.utils.helpers import (
    clean_vlm_output,
    build_recommended_actions,
    current_source_key,
    quadrant_label,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")




def _numbers(text):
    import re
    return set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text))


def _named(zones):
    """Zones identifiees par un nom ; les zones designees par des coordonnees (echec du geocodage) sont ecartees."""
    import re
    return [z for z in zones if not re.search(r"\d\s*°\s*[NSEW]", str(z))]


def _zone_names(res):
    return (_named(res.get("flood", {}).get("affected_zones", []))[:3]
            + _named(res.get("landslide", {}).get("affected_zones", []))[:3])


def _repeats(gen, names):
    return any(gen.count(n) > 1 for n in names)



def _facts(res, stats):
    """Faits transmis au modele : uniquement des valeurs calculees pour cette scene."""
    fl, ls = res.get("flood", {}), res.get("landslide", {})
    lines = [f"Event type (rule-based): {res['event_type']}",
             f"Severity (rule-based): {res['severity']}"]
    et = res["event_type"]
    if fl.get("detected") and et in ("flash_flood", "compound_hazard"):
        lines.append(f"Flood: {fl['flooded_pixels']:,} pixels, {stats.get('affected_area_km2', 0)} km2, "
                     f"max probability {fl['max_probability']}")
        lines.append("Flood zones: " + ("; ".join(_named(fl.get("affected_zones", []))[:3]) or "not identified"))
    if ls.get("detected") and et in ("landslide", "compound_hazard"):
        lines.append(f"Landslide: {ls['landslide_pixels']:,} pixels, max probability {ls['max_probability']}")
        lines.append("Landslide zones: " + ("; ".join(_named(ls.get("affected_zones", []))[:3]) or "not identified"))
    if not fl.get("detected") and not ls.get("detected"):
        lines.append("No flood or landslide detected in the study window")
    else:
        pf, pl = st.session_state.get("pinn_flood"), st.session_state.get("pinn_landslide")
        if et in ("flash_flood", "compound_hazard") and pf:
            lines.append(f"Scenario flood depth (kinematic-wave PINN, {pf.get('rain_mmh', 50):g} mm/h, 1 h): {pf['max_height_m']} m")
        if et in ("landslide", "compound_hazard") and pl:
            lines.append(f"Slope-stability factor of safety (assumed soil parameters): {pl['fs']}")
    return "\n".join(lines)


def _template_narrative(facts):
    return ("Automatic summary from model outputs. " + facts.replace("\n", ". ") +
            ". Results must be confirmed by field inspection.")


def call_vlm(model, proc, stats, img_path, label, adapter=True):
    """Champs structures = regles (fallback_vlm). Le VLM ne redige que la synthese en texte libre ;
    elle est rejetee si elle contient un nombre absent des faits fournis."""
    try:
        from contextlib import nullcontext
        res = fallback_vlm(stats)
        if res["event_type"] == "no_confirmed_event":
            # aucun alea confirme par la regle : pas de redaction par le modele (evite les affirmations non fondees)
            fl, ls = res["flood"], res["landslide"]
            parts = ["No flood or landslide is confirmed by the event rule."]
            if fl["flooded_pixels"]:
                parts.append(f"Flood candidates: {fl['flooded_pixels']:,} pixels, max probability {fl['max_probability']}.")
            if ls["landslide_pixels"]:
                parts.append(f"Landslide candidates: {ls['landslide_pixels']:,} pixels, max probability {ls['max_probability']}.")
            parts.append("These results are automatic and need confirmation by field inspection.")
            res["narrative"] = " ".join(parts)
            res["narrative_source"] = "template (no confirmed event)"
            res["inference_time_s"] = 0.0
            res["vlm_mode"] = label
            return res, None
        facts = _facts(res, stats)
        img = Image.open(img_path).convert("RGB")
        img.thumbnail((512, 512))
        prompt = ("You write a short situation summary (3 sentences, plain text, no JSON) for emergency managers. "
                  "Use ONLY the facts below. Do not invent numbers, places or causes, and do not predict consequences. "
                  "'Max probability' is the detector's confidence, not the chance that an event occurs. "
                  "The last sentence must say that the results need confirmation by field inspection.\n\nFacts:\n" + facts)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to(DEVICE)
        ctx = (model.disable_adapter() if (not adapter and hasattr(model, "disable_adapter")) else nullcontext())
        t0 = time.time()
        with torch.no_grad(), ctx:
            out = model.generate(**inp, max_new_tokens=240, do_sample=False)
        elapsed = time.time() - t0
        gen = proc.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = (bool(gen) and "{" not in gen and _numbers(gen) <= _numbers(facts)
              and gen.rstrip().endswith((".", "!")) and not _repeats(gen, _zone_names(res)))
        res["narrative"] = gen if ok else _template_narrative(facts)
        res["narrative_source"] = "VLM" if ok else "template (VLM output rejected)"
        res["inference_time_s"] = round(elapsed, 2)
        res["vlm_mode"] = label
        return res, None
    except Exception as e:
        return None, str(e)


def fallback_vlm(stats):
    ls     = st.session_state.get("landslide_stats", {})
    lp     = ls.get("landslide_percentage", 0)
    lx     = ls.get("landslide_pixels", 0)
    fp     = stats.get("flood_percentage", 0)
    fz     = [
        z.get("display_name", "—")
        for z in st.session_state.get("flood_zones", [])[:3]
    ]
    lz     = [
        z.get("display_name", "—")
        for z in st.session_state.get("land_zones", [])[:3]
    ]
    fz_raw = st.session_state.get("flood_zones", [])
    lz_raw = st.session_state.get("land_zones", [])
    source = current_source_key()

    # Detection = pixels conserves apres filtrage des petites composantes (50 px glissement) ;
    # une probabilite maximale isolee ne suffit pas.
    land_signal  = lx >= 50
    flood_signal = fp > 0.001 and not (source == "land" and not land_signal)

    et = st.session_state.get("cascade_event_type")   # regle unique : _determine_event_type (pipeline_section)
    if et not in ("flash_flood", "landslide", "compound_hazard", "no_confirmed_event"):
        et = (
            "compound_hazard" if flood_signal and land_signal
            else ("flash_flood" if flood_signal else "landslide")
        )

    sev_base = max(fp, lp)
    sev = (
        "low"       if et == "no_confirmed_event" else
        "critical"  if sev_base > 2    else
        "high"      if sev_base > 0.5  else
        "moderate"  if sev_base > 0.02 or source == "land" else
        "low"
    )

    no_detection = (fp <= 0.001) and (not land_signal)
    if no_detection:
        actions = ["Aucune détection dans la fenêtre d'étude : aucune action déclenchée. "
                   "Vérifier les données d'entrée avant toute conclusion."]
    elif et == "no_confirmed_event":
        actions = ["Aucun aléa confirmé par la règle (§5) : vérifier les candidats détectés avant toute action."]
    else:
        actions = build_recommended_actions(et, fz_raw, lz_raw)

    return {
        "event_type": et,
        "severity":   sev,
        "confidence": (
            "high" if stats.get("max_probability", 0) > 0.8 else "medium"
        ),
        "affected_area_km2": stats.get("affected_area_km2", 0),
        "flood": {
            "detected":           fp > 0.001,
            "flooded_pixels":     stats.get("flooded_pixels", 0),
            "flood_percentage":   round(fp, 4),
            "max_probability":    round(stats.get("max_probability", 0), 3),
            "most_affected_zone": "—" if no_detection else quadrant_label(stats.get("most_affected_zone", "—")),
            "affected_zones": fz or (["—"] if no_detection else [quadrant_label(stats.get("most_affected_zone", "—"))]),
            "key_findings": [
                f"Flood {stats.get('flooded_pixels', 0):,} px ({fp:.4f}%)",
                f"Max prob {stats.get('max_probability', 0):.3f}",
            ],
            "recommended_actions": [
                a for a in actions
                if any(k in a.lower() for k in ("flood", "drainage", "low-lying"))
            ] or actions[:1] if not no_detection else actions,
        },
        "landslide": {
            "detected":               land_signal,
            "landslide_pixels":       lx,
            "landslide_percentage":   round(lp, 4),
            "max_probability":        round(ls.get("max_probability", 0), 3),
            "affected_zones": lz if lz else ["—"],
            "key_findings": [
                f"Landslide {lx:,} px ({lp:.4f}%)"
                if land_signal else "No landslide"
            ],
            "recommended_actions": [
                a for a in actions
                if any(k in a.lower() for k in ("slope", "instability"))
            ] or actions[:1] if not no_detection else [],
        },
        "confidence_score":  round(
    0.5 * stats.get("max_probability", 0)
    + 0.5 * min(1.0, np.log1p(fp) / np.log1p(50)),
    3
),
        "vlm_mode":          "Fallback (local)",
        "inference_time_s":  0.0,
        "narrative":         None,
    }