"""
prompts.py
Prompts structurés pour le VLM (Qwen2-VL)
Aligné avec le project summary § "Structured evidence statements and confidence levels"
"""

# ─── SITREP PROMPT ──────────────────────────────────────────────────

SITREP_SYSTEM_PROMPT = """
You are a disaster response analyst specialized in post-event impact assessment.
Your task is to produce structured Situation Reports (SITREPs) based on Earth Observation data.

Guidelines:
1. Be concise but comprehensive
2. Use evidence from multiple sources (SAR, optical, terrain)
3. Provide confidence levels for each finding
4. Prioritize urban areas and infrastructure
5. Format output as valid JSON with the specified fields
"""

SITREP_USER_PROMPT_TEMPLATE = """
Based on the following EO data analysis, produce a structured SITREP:

EVENT: {event_name}
TIMESTAMP: {timestamp}

DETECTION SUMMARY:
- Flood detected: {flood_pixels:,} pixels ({flood_percentage:.1f}%)
- Flood max confidence: {flood_conf:.3f}
- Landslide detected: {ls_pixels:,} pixels
- Landslide max confidence: {ls_conf:.3f}
- Event type: {event_type}
- Severity: {severity}

PRIORITY ZONES:
{priority_zones_str}

PHYSICAL PARAMETERS:
- Flood height (PINN): {flood_height_m:.2f} m
- Landslide FS (PINN): {ls_fs:.3f}
- Stability: {stability}

WORLDCOVER SUMMARY:
{wc_summary}

RECOMMENDATIONS:
{recommendations}

OUTPUT JSON FORMAT:
{{
  "hazard_type": "flood" | "landslide" | "compound",
  "severity": "critical" | "high" | "medium" | "low",
  "confidence_level": "high" | "medium" | "low",
  "affected_area_km2": float,
  "priority_zones": [
    {{"rank": int, "location": str, "lat": float, "lon": float, "risk": str, "action": str}}
  ],
  "recommendations": [str],
  "evidence_summary": str,
  "uncertainties": [str]
}}
"""


# ─── VLM PROMPTS ────────────────────────────────────────────────────

VLM_ANALYSIS_PROMPT = """
Analyze this scene and identify potential hazard areas:

Scene context: {context}
Detection results: Flood probability map and Landslide probability map

Please identify:
1. Areas with high flood probability (>0.7)
2. Areas with high landslide probability (>0.6)
3. Locations where flood and landslide overlap
4. Urban areas at risk
5. Evidence supporting each detection

Provide a structured analysis with confidence levels.
"""


def build_sitrep_prompt(
    event_name: str,
    timestamp: str,
    flood_pixels: int,
    flood_percentage: float,
    flood_conf: float,
    ls_pixels: int,
    ls_conf: float,
    event_type: str,
    severity: str,
    priority_zones: list,
    flood_height_m: float,
    ls_fs: float,
    stability: str,
    wc_stats: dict,
    recommendations: list,
) -> str:
    """
    Construit le prompt SITREP complet.
    """
    # Formater les zones prioritaires
    priority_zones_str = ""
    for z in priority_zones[:5]:
        priority_zones_str += f"- #{z['rank']} {z['type'].upper()}: {z.get('location', 'Unknown')} (lat={z.get('lat', 0):.4f}, lon={z.get('lon', 0):.4f}) - {z.get('priority', 'MEDIUM')}\n"
    
    # Résumé WorldCover
    if wc_stats:
        wc_summary = f"Built-up: {wc_stats.get('Built-up', {}).get('pixels', 0):,} px, Water: {wc_stats.get('Permanent water', {}).get('pixels', 0):,} px"
    else:
        wc_summary = "Not available"
    
    # Recommandations
    recommendations_str = "\n".join([f"- {r}" for r in recommendations[:5]])
    
    return SITREP_USER_PROMPT_TEMPLATE.format(
        event_name=event_name,
        timestamp=timestamp,
        flood_pixels=flood_pixels,
        flood_percentage=flood_percentage,
        flood_conf=flood_conf,
        ls_pixels=ls_pixels,
        ls_conf=ls_conf,
        event_type=event_type,
        severity=severity,
        priority_zones_str=priority_zones_str,
        flood_height_m=flood_height_m,
        ls_fs=ls_fs,
        stability=stability,
        wc_summary=wc_summary,
        recommendations=recommendations_str,
    )