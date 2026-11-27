"""
Classement des zones a examiner en premier, calcule a partir des detections.

Ce module ne contient aucune donnee fixe : il enveloppe src.pipeline.impact_stats.get_hotspot_ranking,
qui utilise le `priority_score` du geocodeur (score relatif a la scene, voir sa docstring).
"""
from typing import List, Optional
from src.pipeline.impact_stats import get_hotspot_ranking


def rank_hotspots(flood_zones: List[dict], landslide_zones: Optional[List[dict]] = None,
                  max_zones: int = 10) -> list:
    """flood_zones / landslide_zones : sorties de geocoder.analyze_detections."""
    return get_hotspot_ranking(flood_zones or [], landslide_zones or [], None, max_zones)
