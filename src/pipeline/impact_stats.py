"""
impact_stats.py
Statistiques d'impact : zones affectées par type d'occupation du sol
Aligné avec le project summary § "Post-event impact outputs"
"""
import numpy as np
from typing import Dict, Optional

# Classes WorldCover ESA
WORLDCOVER_CLASSES = {
    10: {"name": "Tree cover", "color": "#006400", "risk_factor": 0.3},
    20: {"name": "Shrubland", "color": "#ffbb22", "risk_factor": 0.4},
    30: {"name": "Grassland", "color": "#ffff4c", "risk_factor": 0.5},
    40: {"name": "Cropland", "color": "#f096ff", "risk_factor": 0.6},
    50: {"name": "Built-up", "color": "#fa0000", "risk_factor": 1.0},
    60: {"name": "Bare/sparse veg", "color": "#b4b4b4", "risk_factor": 0.3},
    80: {"name": "Permanent water", "color": "#0064c8", "risk_factor": 0.0},
    90: {"name": "Herbaceous wetland", "color": "#0096a0", "risk_factor": 0.8},
}


def get_impact_stats(
    flood_mask: np.ndarray,
    ls_mask: np.ndarray,
    wc_arr: Optional[np.ndarray] = None,
    prob_flood: Optional[np.ndarray] = None,
    prob_ls: Optional[np.ndarray] = None,
) -> Dict:
    """
    Statistiques d'impact : zones affectées par type d'occupation du sol.
    
    Args:
        flood_mask: Masque binaire flood (H, W)
        ls_mask: Masque binaire landslide (H, W)
        wc_arr: WorldCover array (H, W) avec classes ESA
        prob_flood: Carte de probabilité flood (H, W)
        prob_ls: Carte de probabilité landslide (H, W)
    
    Returns:
        Dictionnaire avec statistiques détaillées
    """
    H, W = flood_mask.shape
    stats = {
        "flood": {
            "total_pixels": int(flood_mask.sum()),
            "percentage": float(flood_mask.mean() * 100),
            "by_class": {},
            "urban_pixels": 0,
            "water_pixels": 0,
        },
        "landslide": {
            "total_pixels": int(ls_mask.sum()),
            "percentage": float(ls_mask.mean() * 100),
            "by_class": {},
            "urban_pixels": 0,
        },
        "exposure": {
            "total_built_up": 0,
            "built_up_flood_intersection": 0,
            "built_up_ls_intersection": 0,
        },
        "confidence": {
            "flood_mean": float(prob_flood.mean()) if prob_flood is not None else 0.0,
            "flood_max": float(prob_flood.max()) if prob_flood is not None else 0.0,
            "ls_mean": float(prob_ls.mean()) if prob_ls is not None else 0.0,
            "ls_max": float(prob_ls.max()) if prob_ls is not None else 0.0,
        }
    }
    
    # ─── Si WorldCover disponible ──────────────────────────
    if wc_arr is not None and wc_arr.shape == (H, W):
        valid_classes = [c for c in np.unique(wc_arr) if c in WORLDCOVER_CLASSES]
        
        for cls in valid_classes:
            class_info = WORLDCOVER_CLASSES[cls]
            class_mask = (wc_arr == cls)
            class_pixels = class_mask.sum()
            
            if class_pixels == 0:
                continue
            
            # Flood par classe
            flood_px = np.sum(flood_mask & class_mask)
            if flood_px > 0:
                stats["flood"]["by_class"][class_info["name"]] = {
                    "pixels": int(flood_px),
                    "percentage": float(flood_px / class_pixels * 100),
                    "risk_factor": class_info["risk_factor"],
                }
            
            # Landslide par classe
            ls_px = np.sum(ls_mask & class_mask)
            if ls_px > 0:
                stats["landslide"]["by_class"][class_info["name"]] = {
                    "pixels": int(ls_px),
                    "percentage": float(ls_px / class_pixels * 100),
                    "risk_factor": class_info["risk_factor"],
                }
        
        # Urbain (Built-up = 50)
        urban_mask = (wc_arr == 50)
        stats["exposure"]["total_built_up"] = int(urban_mask.sum())
        stats["exposure"]["built_up_flood_intersection"] = int(np.sum(flood_mask & urban_mask))
        stats["exposure"]["built_up_ls_intersection"] = int(np.sum(ls_mask & urban_mask))
        
        # Eau permanente (80)
        water_mask = (wc_arr == 80)
        stats["flood"]["water_pixels"] = int(np.sum(flood_mask & water_mask))
        
        # Urbain dans flood
        stats["flood"]["urban_pixels"] = int(np.sum(flood_mask & urban_mask))
        stats["landslide"]["urban_pixels"] = int(np.sum(ls_mask & urban_mask))
    
    # ─── Zones affectées (résumé) ──────────────────────────
    stats["summary"] = {
        "flood_affected_classes": len(stats["flood"]["by_class"]),
        "ls_affected_classes": len(stats["landslide"]["by_class"]),
        "urban_exposure_km2": round(stats["exposure"]["total_built_up"] * 0.0001, 2),
        "urban_flood_km2": round(stats["flood"]["urban_pixels"] * 0.0001, 2),
        "urban_ls_km2": round(stats["landslide"]["urban_pixels"] * 0.0001, 2),
    }
    
    return stats


_PRIO_EN = {"CRITIQUE": "CRITICAL", "ÉLEVÉ": "HIGH", "MODÉRÉ": "MEDIUM", "FAIBLE": "LOW"}


def get_hotspot_ranking(
    flood_zones: list,
    ls_zones: list,
    wc_arr: Optional[np.ndarray] = None,   # conserve pour compatibilite ; non utilise
    max_zones: int = 10
) -> list:
    """
    Liste unique de zones a examiner en premier.

    Le score de chaque zone est le `priority_score` calcule par le geocodeur :
    0,6 x (pixels / pixels de la plus grande zone du meme aleas) + 0,4 x (probabilite moyenne / maximum du meme aleas).
    Il est donc RELATIF a l'aleas et a la scene : il classe les zones entre elles et n'est pas un niveau de risque
    absolu. Les listes inondation et glissement sont fusionnees par ordre de score decroissant ; l'aleas est indique.
    """
    zones = []
    for hazard, zs in (("flood", flood_zones), ("landslide", ls_zones)):
        for z in zs or []:
            zones.append({
                "type": hazard,
                "location": z.get("display_name") or z.get("address", "Unknown"),
                "address": z.get("address", ""),
                "lat": z.get("centroid_lat"),
                "lon": z.get("centroid_lon"),
                "pixels": z.get("pixels", 0),
                "prob_mean": z.get("prob_mean", 0.0),
                "score": float(z.get("priority_score", 0.0)),
                "priority": _PRIO_EN.get(z.get("priority", ""), "MEDIUM"),
                "recommendation": ("Verify flooded roads and drainage on site" if hazard == "flood"
                                   else "Inspect slope stability on site"),
            })
    zones.sort(key=lambda x: x["score"], reverse=True)
    for i, z in enumerate(zones[:max_zones]):
        z["rank"] = i + 1
    return zones[:max_zones]
