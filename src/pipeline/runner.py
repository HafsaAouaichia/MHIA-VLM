"""
Orchestrateur principal — relie tous les modules.
Remplace la logique dispersée dans appi.py.
"""
import numpy as np
import torch
from src.config.settings import CFG
from src.pipeline.preprocessor      import build_stack
from src.pipeline.flood_detector    import detect_flood
from src.pipeline.landslide_detector import detect_landslide
from src.pipeline.pinn_flood        import run_pinn_swe
from src.pipeline.pinn_landslide    import run_pinn_tpm
from src.pipeline.disambiguator     import disambiguate
from src.services.geocoder          import reverse_geocode
from src.services.hotspot_scorer    import score_hotspots
from src.services.history_store     import save_to_history
from src.utils.modality_flag        import get_modality_flag


def run_full_pipeline(geotiff_bytes: bytes) -> dict:
    # S0 — Stack
    stack, meta = build_stack(geotiff_bytes)

    # Détection modalité disponible
    modality = get_modality_flag(stack)

    # S1/S2 — Détection
    flood_mask,    flood_probs    = detect_flood(stack, meta)
    landslide_mask, landslide_probs = detect_landslide(stack, meta)

    # Géocodage des zones prioritaires
    flood_zones    = reverse_geocode(flood_mask,    meta)
    landslide_zones = reverse_geocode(landslide_mask, meta)

    # S4 — Modules physiques
    pinn_flood_out    = run_pinn_swe(flood_zones,    meta)
    pinn_landslide_out = run_pinn_tpm(landslide_zones, meta)

    # S3 — Désambiguïsation
    final_zones = disambiguate(
        flood_mask, landslide_mask,
        flood_probs, landslide_probs,
        pinn_flood_out, pinn_landslide_out,
        meta
    )

    # Hotspots
    hotspots = score_hotspots(final_zones, meta)

    # Sauvegarde historique
    results = {
        "stack"           : stack,
        "meta"            : meta,
        "flood_mask"      : flood_mask,
        "landslide_mask"  : landslide_mask,
        "flood_zones"     : flood_zones,
        "landslide_zones" : landslide_zones,
        "pinn_flood"      : pinn_flood_out,
        "pinn_landslide"  : pinn_landslide_out,
        "final_zones"     : final_zones,
        "hotspots"        : hotspots,
        "modality"        : modality,
    }
    save_to_history(results)
    return results