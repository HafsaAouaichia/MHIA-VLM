"""
VLM Zero-shot — Génération de rapport de situation structuré (JSON)
Étape 4 du pipeline MHIA-VLM
Utilise l'API Google Gemini comme VLM (GRATUIT)
"""
import json
import numpy as np
import rasterio
import requests
import os
import base64
from PIL import Image
import io

# ── Config ─────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-2.0-flash"   # Gratuit : 15 req/min, pas de thinking
GEMINI_URL     = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"

OUT_DIR = "outputs/algiers"
os.makedirs(OUT_DIR, exist_ok=True)


def load_detection_stats():
    """Charger les statistiques de détection depuis les GeoTIFF."""
    with rasterio.open(f"{OUT_DIR}/algiers_flood_prob.tif") as src:
        prob_map  = src.read(1)
        transform = src.transform
        crs       = src.crs

    with rasterio.open(f"{OUT_DIR}/algiers_flood_mask.tif") as src:
        flood_map = src.read(1)

    H, W = flood_map.shape
    h2, w2 = H // 2, W // 2

    # Stats globales
    total_pixels   = flood_map.size
    flooded_pixels = int(flood_map.sum())
    flood_pct      = float(flood_map.mean() * 100)
    max_prob       = float(prob_map.max())
    mean_prob      = float(prob_map[flood_map == 1].mean()) if flooded_pixels > 0 else 0.0

    # Stats par zone géographique
    zones = {
        "nord_ouest_cote":      float(flood_map[:h2, :w2].mean() * 100),
        "nord_est_cote":        float(flood_map[:h2, w2:].mean() * 100),
        "sud_ouest_tell_atlas": float(flood_map[h2:, :w2].mean() * 100),
        "sud_est_tell_atlas":   float(flood_map[h2:, w2:].mean() * 100),
    }

    most_affected = max(zones, key=zones.get)

    return {
        "event_date":         "2021-10-09",
        "location":           "Wilaya d'Alger, Algérie",
        "coordinates_bbox":   "36.5-36.9°N, 2.9-3.3°E",
        "total_pixels":       total_pixels,
        "flooded_pixels":     flooded_pixels,
        "flood_percentage":   round(flood_pct, 4),
        "max_probability":    round(max_prob, 4),
        "mean_probability":   round(mean_prob, 4),
        "zone_stats":         {k: round(v, 4) for k, v in zones.items()},
        "most_affected_zone": most_affected,
        "model":              "Flood-Full-22ch SegFormer-B2",
        "model_iou":          0.787,
    }


def generate_situation_report(stats: dict) -> dict:
    """Appel Gemini API pour générer le rapport structuré JSON."""

    prompt = f"""You are a flood analyst. Respond ONLY with a valid JSON object, no markdown, no text before or after.

Flood detection stats for Algiers, Algeria, October 2021:
- Flooded pixels: {stats['flooded_pixels']} ({stats['flood_percentage']:.4f}% of area)
- Max flood probability: {stats['max_probability']}
- Zone stats (%): {json.dumps(stats['zone_stats'])}
- Most affected zone: {stats['most_affected_zone']}

Return this exact JSON (fill in the values):
{{"situation_report":{{"event_id":"CS-1-ALG-2021-10","event_type":"flash_flood","severity":"<low|moderate|high|critical>","confidence":"<low|medium|high>","affected_area_km2":<number>,"flood_extent_percentage":{stats['flood_percentage']},"priority_zones":[{{"zone_name":"nord_ouest_cote","flood_percentage":{stats['zone_stats']['nord_ouest_cote']},"risk_level":"<level>","recommended_action":"<action>"}},{{"zone_name":"nord_est_cote","flood_percentage":{stats['zone_stats']['nord_est_cote']},"risk_level":"<level>","recommended_action":"<action>"}},{{"zone_name":"sud_ouest_tell_atlas","flood_percentage":{stats['zone_stats']['sud_ouest_tell_atlas']},"risk_level":"<level>","recommended_action":"<action>"}},{{"zone_name":"sud_est_tell_atlas","flood_percentage":{stats['zone_stats']['sud_est_tell_atlas']},"risk_level":"<level>","recommended_action":"<action>"}}],"key_findings":["<finding1>","<finding2>","<finding3>"],"limitations":["<limit1>","<limit2>"],"recommended_actions":["<action1>","<action2>","<action3>"],"data_sources":{{"sar":"Sentinel-1 IW GRD","optical":"Sentinel-2 L2A","dem":"Copernicus DEM GLO-30","model":"SegFormer-B2 22-channel"}},"generated_by":"MHIA-VLM pipeline","model_performance":{{"iou_score":0.787,"training_dataset":"Sen1Floods11"}}}}}}"""

    # ── Payload Gemini REST API ────────────────────────────
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 8192
        }
    }

    headers = {"Content-Type": "application/json"}

    response = requests.post(GEMINI_URL, headers=headers, json=payload)

    if response.status_code != 200:
        raise Exception(f"Gemini API error {response.status_code}: {response.text}")

    # ── DEBUG : afficher la réponse brute complète ─────────
    result = response.json()
    print("\n   [DEBUG] Clés candidates[0]:", list(result["candidates"][0].keys()))
    print("   [DEBUG] finishReason:", result["candidates"][0].get("finishReason", "?"))
    parts = result["candidates"][0]["content"]["parts"]
    print(f"   [DEBUG] Nombre de parts: {len(parts)}")
    for idx, p in enumerate(parts):
        keys = list(p.keys())
        preview = str(p.get("text", p.get("thought", "")))[:120].replace("\n", " ")
        print(f"   [DEBUG] part[{idx}] keys={keys} → {preview!r}")

    # Gemini 2.5 thinking : on prend TOUTES les parts "text" (pas "thought")
    content = ""
    for part in parts:
        # Les parts "thought" ont thought=True, les parts texte ont uniquement "text"
        if "text" in part and not part.get("thought", False):
            content += part["text"]

    # Si vide, prendre n'importe quelle part text
    if not content.strip():
        for part in parts:
            if "text" in part:
                content += part["text"]

    content = content.strip()
    print(f"   [DEBUG] Contenu extrait ({len(content)} chars): {content[:200]!r}")

    # Nettoyage markdown si présent (```json ... ```)
    if "```" in content:
        blocks = content.split("```")
        for block in blocks:
            block = block.strip()
            if block.startswith("json"):
                block = block[4:].strip()
            if block.startswith("{"):
                content = block
                break

    # Extraction JSON robuste : trouver le premier { ... } complet
    start = content.find("{")
    if start == -1:
        raise ValueError(f"Aucun JSON trouvé dans la réponse:\n{content[:500]}")

    depth = 0
    end = start
    for i, ch in enumerate(content[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    json_str = content[start:end]
    return json.loads(json_str)


def main():
    print("=" * 60)
    print("MHIA-VLM — Génération rapport de situation (Gemini)")
    print("=" * 60)

    # 1. Charger stats de détection
    print("\n1. Chargement des statistiques de détection...")
    stats = load_detection_stats()
    print(f"   Pixels inondés : {stats['flooded_pixels']:,}")
    print(f"   Surface        : {stats['flood_percentage']:.4f}%")
    print(f"   Zone + touchée : {stats['most_affected_zone']}")

    # 2. Sauvegarder les stats brutes
    with open(f"{OUT_DIR}/detection_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"   Stats sauvegardées → {OUT_DIR}/detection_stats.json")

    # 3. Appel Gemini API
    if not GEMINI_API_KEY:
        print("\n⚠ GEMINI_API_KEY non définie — génération JSON locale (fallback)...")
        report = _fallback_report(stats)
    else:
        print(f"\n2. Appel Gemini API ({GEMINI_MODEL})...")
        try:
            report = generate_situation_report(stats)
            print("   Rapport généré ✅")
        except Exception as e:
            print(f"   ⚠ Erreur API : {e}")
            print("   → Utilisation du fallback local...")
            report = _fallback_report(stats)

    # 4. Sauvegarder rapport
    out_path = f"{OUT_DIR}/situation_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Rapport sauvegardé → {out_path}")
    print("\nContenu du rapport :")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _fallback_report(stats: dict) -> dict:
    """Rapport JSON local si l'API est indisponible."""
    return {
        "situation_report": {
            "event_id": "CS-1-ALG-2021-10",
            "event_type": "flash_flood",
            "severity": "moderate",
            "confidence": "medium",
            "affected_area_km2": round(stats["flooded_pixels"] * 0.0001, 2),
            "flood_extent_percentage": stats["flood_percentage"],
            "priority_zones": [
                {
                    "zone_name": z,
                    "flood_percentage": v,
                    "risk_level": "high" if v > 0.1 else "moderate",
                    "recommended_action": "Deploy field assessment team"
                }
                for z, v in stats["zone_stats"].items() if v > 0
            ],
            "key_findings": [
                f"Flood detected over {stats['flooded_pixels']:,} pixels ({stats['flood_percentage']:.4f}% of study area)",
                f"Most affected zone: {stats['most_affected_zone'].replace('_', ' ')}",
                f"Maximum flood probability: {stats['max_probability']:.3f}"
            ],
            "limitations": [
                "Model trained on global datasets, not Algeria-specific",
                "0.06% detection may underestimate actual flood extent due to urban masking"
            ],
            "recommended_actions": [
                "Deploy field assessment teams to El Harrach basin",
                "Monitor Oued Beni Messous and coastal drainage channels",
                "Issue advisory for Bab El Oued low-lying areas"
            ],
            "data_sources": {
                "sar": "Sentinel-1 IW GRD",
                "optical": "Sentinel-2 L2A",
                "dem": "Copernicus DEM GLO-30",
                "model": "SegFormer-B2 22-channel"
            },
            "generated_by": "MHIA-VLM pipeline",
            "model_performance": {
                "iou_score": 0.787,
                "training_dataset": "Sen1Floods11"
            }
        }
    }


if __name__ == "__main__":
    main()
