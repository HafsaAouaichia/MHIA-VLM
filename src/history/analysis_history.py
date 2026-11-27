"""
Historique des analyses — MHIA-VLM
Sauvegarde et charge les analyses passées depuis un fichier JSON local
"""
import json
import os
from datetime import datetime


HISTORY_PATH = "outputs/history/analysis_history.json"


def save_analysis(
    event_name,
    flood_stats=None,
    pinn_flood=None,
    pinn_landslide=None,
    vlm_result=None,
    pdf_path=None,
):
    """Sauvegarde une analyse dans l'historique."""
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

    # Charger l'historique existant
    history = load_history()

    # Créer l'enregistrement
    record = {
        "id":         len(history) + 1,
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "event_name": event_name,
        "flood": {
            "pixels":      flood_stats.get("flooded_pixels",   0) if flood_stats else 0,
            "percentage":  flood_stats.get("flood_percentage", 0) if flood_stats else 0,
            "max_prob":    flood_stats.get("max_probability",  0) if flood_stats else 0,
            "area_km2":    flood_stats.get("affected_area_km2",0) if flood_stats else 0,
            "most_affected": flood_stats.get("most_affected_zone","—") if flood_stats else "—",
            "zone_stats":  flood_stats.get("zone_stats", {})       if flood_stats else {},
        },
        "pinn": {
            "flood_h_max": pinn_flood.get("max_height_m", 0) if pinn_flood else 0,
            "land_fs":     pinn_landslide.get("fs", 0)       if pinn_landslide else 0,
            "land_pore":   pinn_landslide.get("pore_kpa", 0) if pinn_landslide else 0,
        },
        "vlm": {
            "severity":       vlm_result.get("severity",       "—") if vlm_result else "—",
            "confidence":     vlm_result.get("confidence",     "—") if vlm_result else "—",
            "conf_score":     vlm_result.get("confidence_score", 0) if vlm_result else 0,
            "mode":           vlm_result.get("vlm_mode",       "—") if vlm_result else "—",
            "inference_time": vlm_result.get("inference_time_s",0)  if vlm_result else 0,
        },
        "pdf_path": pdf_path or "",
    }

    history.append(record)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    return record


def load_history():
    """Charge l'historique des analyses."""
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def delete_record(record_id):
    """Supprime un enregistrement de l'historique."""
    history = load_history()
    history = [r for r in history if r["id"] != record_id]
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def clear_history():
    """Vide tout l'historique."""
    if os.path.exists(HISTORY_PATH):
        os.remove(HISTORY_PATH)