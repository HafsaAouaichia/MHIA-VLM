# """
# Reverse geocoding — MHIA-VLM
# Correction principale : bbox passée en paramètre (pas hardcodée Algiers)
# → compatible Souk Ahras (lon≈7.8), Sidi Yahia (lon≈3.0), custom

# AMÉLIORATION v2 :
# - Ajout de "(estimé)" pour les noms éloignés > 500m
# - Nettoyage des noms (suppression des préfixes inutiles)
# - Hiérarchie de noms plus robuste
# - Cache pour éviter les appels répétés
# """
# import numpy as np
# import time
# import math
# import re
# from rasterio.transform import xy
# from pyproj import Transformer
# from geopy.geocoders import Nominatim
# from geopy.extra.rate_limiter import RateLimiter
# from geopy.distance import geodesic
# from scipy import ndimage

# THRESHOLDS = {
#     "flood":     0.5,
#     "landslide": 0.35,
# }

# DEFAULT_BBOX = (19.0, 37.5, -8.7, 12.0)  # Algérie entière

# # Cache pour les appels Nominatim
# _GEOCODE_CACHE = {}


# def _is_outside_bbox(lat, lon, bbox):
#     lat_min, lat_max, lon_min, lon_max = bbox
#     return not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max)


# def _clean_display_name(display_name):
#     """Nettoie les noms affichés."""
#     if not display_name:
#         return "Zone inconnue"
    
#     # Supprimer les préfixes inutiles
#     prefixes = ["Zone ", "Area ", "Region ", "Région "]
#     for p in prefixes:
#         if display_name.startswith(p):
#             display_name = display_name[len(p):]
    
#     # Supprimer les coordonnées dans le nom
#     display_name = re.sub(r'\([0-9.-]+°[NS], [0-9.-]+°[EW]\)', '', display_name)
#     display_name = re.sub(r'[0-9.-]+°[NS], [0-9.-]+°[EW]', '', display_name)
    
#     # Supprimer les répétitions de virgules
#     display_name = re.sub(r',\s*,', ',', display_name)
    
#     # Nettoyer les espaces
#     display_name = ' '.join(display_name.split())
    
#     return display_name


# def _try_nominatim(geocode_fn, lat, lon, language='fr'):
#     """
#     Essaie Nominatim avec plusieurs formats.
#     Retourne les informations complètes avec les coordonnées du lieu trouvé.
#     """
#     try:
#         loc = geocode_fn(f"{lat:.5f}, {lon:.5f}", language=language,
#                          exactly_one=True, timeout=8)
#         if loc:
#             addr = loc.raw.get("address", {})
            
#             # Récupérer les coordonnées du lieu trouvé
#             found_lat = loc.raw.get("lat")
#             found_lon = loc.raw.get("lon")
            
#             # Hiérarchie des noms (du plus précis au plus général)
#             quartier = (
#                 addr.get("suburb") or
#                 addr.get("neighbourhood") or
#                 addr.get("hamlet") or
#                 addr.get("village") or
#                 addr.get("town") or
#                 addr.get("city_district") or
#                 addr.get("city") or
#                 None
#             )
            
#             commune = (
#                 addr.get("city_district") or
#                 addr.get("municipality") or
#                 addr.get("county") or
#                 addr.get("district") or
#                 addr.get("city") or
#                 None
#             )
            
#             wilaya = addr.get("state") or addr.get("region") or "Alger"
#             road = addr.get("road", "")
            
#             # Construction du nom affiché
#             if quartier and commune and quartier != commune:
#                 display_name = f"{quartier}, {commune}"
#             elif quartier:
#                 display_name = quartier
#             elif commune:
#                 display_name = commune
#             else:
#                 # Fallback sur le nom complet
#                 display_name = loc.address.split(',')[0] if loc.address else f"{lat:.4f}N, {lon:.4f}E"
            
#             display_name = _clean_display_name(display_name)
            
#             return {
#                 "quartier": quartier or "—",
#                 "commune": commune or "—",
#                 "wilaya": wilaya,
#                 "road": road,
#                 "address": loc.address,
#                 "display_name": display_name,
#                 "raw": addr,
#                 "found_lat": float(found_lat) if found_lat else None,
#                 "found_lon": float(found_lon) if found_lon else None,
#             }
#     except Exception:
#         time.sleep(0.5)
#     return None


# def pixels_to_gps(rows, cols, transform, crs_epsg):
#     """Convertit des coordonnées pixel en lat/lon WGS84."""
#     transformer = Transformer.from_crs(crs_epsg, 4326, always_xy=True)
#     return [(float(lat), float(lon))
#             for r, c in zip(rows, cols)
#             for x, y in [xy(transform, int(r), int(c))]
#             for lon, lat in [transformer.transform(x, y)]]


# def get_zone_hotspots(prob_map, transform, crs_epsg,
#                       threshold=0.5, max_zones=6, min_pixels=100,
#                       bbox=None, dem_array=None):
#     """
#     Identifie les zones de détection par composantes connexes.
#     Si dem_array est fourni, les pixels avec DEM <= 5 (mer) sont exclus.
#     """
#     if bbox is None:
#         bbox = DEFAULT_BBOX

#     # Masque : probabilité > seuil ET (si DEM dispo) DEM > 5
#     if dem_array is not None:
#         # Redimensionner le DEM si nécessaire (même taille que prob_map)
#         if dem_array.shape != prob_map.shape:
#             from scipy.ndimage import zoom
#             h, w = prob_map.shape
#             zh, zw = h / dem_array.shape[0], w / dem_array.shape[1]
#             dem_resized = zoom(dem_array, (zh, zw), order=1)
#         else:
#             dem_resized = dem_array
        
#         # Masque : probabilité > seuil ET DEM > 5m (exclure mer et plages)
#         mask = (prob_map > threshold) & (dem_resized > 5)
#         print(f"  🌊 Filtre DEM: {mask.sum():,} pixels terrestres conservés (>5m)")
#     else:
#         mask = (prob_map > threshold)
    
#     if mask.sum() == 0:
#         return []

#     # Nettoyage morphologique
#     from scipy.ndimage import binary_opening, label, find_objects
#     mask = binary_opening(mask, structure=np.ones((3, 3)))
#     labeled, _ = label(mask)
#     objects = find_objects(labeled)

#     transformer = Transformer.from_crs(crs_epsg, 4326, always_xy=True)
#     zones = []

#     for i, slc in enumerate(objects, start=1):
#         if slc is None:
#             continue
#         sub = labeled[slc]
#         component = (sub == i)
#         px_count = int(component.sum())
#         if px_count < min_pixels:
#             continue

#         rows_c, cols_c = np.where(component)
#         rows_c += slc[0].start
#         cols_c += slc[1].start

#         c_row = int(rows_c.mean())
#         c_col = int(cols_c.mean())

#         x, y = xy(transform, c_row, c_col)
#         lon, lat = transformer.transform(x, y)

#         if _is_outside_bbox(lat, lon, bbox):
#             print(f"  Zone {i} hors bbox ({lat:.4f}N, {lon:.4f}E) ignorée")
#             continue

#         zones.append({
#             "component_id":   i,
#             "pixels":         px_count,
#             "area_km2":       round(px_count * 0.0001, 4),
#             "centroid_lat":   round(float(lat), 5),
#             "centroid_lon":   round(float(lon), 5),
#             "max_prob":       round(float(prob_map[rows_c, cols_c].max()), 4),
#             "prob_mean":      round(float(prob_map[rows_c, cols_c].mean()), 4),
#             "centroid_pixel": (c_row, c_col),
#         })

#     zones.sort(key=lambda z: z["max_prob"] * math.log1p(z["pixels"]), reverse=True)
#     return zones[:max_zones]


# def reverse_geocode_zones(zones, max_zones=6, language='fr'):
#     """
#     Reverse geocoding des centroïdes avec OSM.
#     Vérifie la distance entre le point et le lieu trouvé.
#     Ajoute "(estimé)" si la distance > 500m.
#     """
#     if not zones:
#         return zones

#     geolocator = Nominatim(user_agent="mhia_vlm_geocoder_v6")
#     geocode_fn = RateLimiter(geolocator.reverse, min_delay_seconds=1.0,
#                               max_retries=2, error_wait_seconds=2.0)
    
#     enriched = []
#     for zone in zones[:max_zones]:
#         lat, lon = zone["centroid_lat"], zone["centroid_lon"]
#         zid = zone.get("component_id", "?")
        
#         # Cache
#         cache_key = f"{lat:.5f}_{lon:.5f}_{language}"
#         if cache_key in _GEOCODE_CACHE:
#             result = _GEOCODE_CACHE[cache_key]
#         else:
#             result = _try_nominatim(geocode_fn, lat, lon, language)
#             _GEOCODE_CACHE[cache_key] = result
        
#         if result:
#             # Calculer la distance entre le point et le lieu trouvé
#             distance = None
#             if result.get("found_lat") and result.get("found_lon"):
#                 found_lat = result["found_lat"]
#                 found_lon = result["found_lon"]
#                 distance = geodesic((lat, lon), (found_lat, found_lon)).meters
                
#                 if distance > 500:  # Plus de 500m
#                     display_name = f"{result['display_name']} (estimé)"
#                     print(f"  ⚠️ Zone {zid}: nom estimé à {distance:.0f}m")
#                 else:
#                     display_name = result['display_name']
                
#                 zone["geocode_distance_m"] = round(distance, 0)
#             else:
#                 display_name = result['display_name']
#                 zone["geocode_distance_m"] = None
            
#             # Si le nom contient "road" ou "rue" et pas de quartier/commune
#             if result.get("road") and not result.get("quartier") and not result.get("commune"):
#                 road_name = result.get("road", "")
#                 if road_name:
#                     if result.get("commune") != "—":
#                         display_name = f"{road_name}, {result['commune']}"
#                     else:
#                         display_name = road_name
            
#             zone.update({
#                 "address": result["address"],
#                 "quartier": result["quartier"],
#                 "commune": result["commune"],
#                 "wilaya": result["wilaya"],
#                 "road": result["road"],
#                 "display_name": display_name,
#                 "geocode_raw": result["raw"],
#             })
#         else:
#             # Aucun nom trouvé
#             zone.update({
#                 "address": f"{lat:.4f}N, {lon:.4f}E",
#                 "quartier": "—",
#                 "commune": "—",
#                 "wilaya": "—",
#                 "road": "",
#                 "display_name": f"Zone {zid} (non identifiée)",
#                 "geocode_distance_m": None,
#             })
#         enriched.append(zone)
#     return enriched


# def rank_zones_by_priority(zones, hazard_type="flood"):
#     """Classe les zones par score de priorité."""
#     if not zones:
#         return []
    
#     max_px   = max(z["pixels"]   for z in zones) or 1
#     max_prob = max(z["prob_mean"] for z in zones) or 0.01
    
#     for zone in zones:
#         norm_px   = zone["pixels"]    / max_px
#         norm_prob = zone["prob_mean"] / max_prob
#         score     = 0.6 * norm_px + 0.4 * norm_prob
#         zone["priority_score"] = round(score, 3)
        
#         if score >= 0.7:
#             zone["priority"], zone["color"] = "CRITIQUE", "#ff4444"
#         elif score >= 0.4:
#             zone["priority"], zone["color"] = "ÉLEVÉ",    "#ffaa00"
#         elif score >= 0.2:
#             zone["priority"], zone["color"] = "MODÉRÉ",   "#00d4ff"
#         else:
#             zone["priority"], zone["color"] = "FAIBLE",   "#00ff88"
    
#     return sorted(zones, key=lambda x: x["priority_score"], reverse=True)


# def analyze_detections(prob_map, transform, crs_epsg,
#                         hazard_type="flood", threshold=None,
#                         max_zones=6, do_geocoding=True, bbox=None,
#                         dem_array=None):
#     """
#     Pipeline complet. bbox=(lat_min, lat_max, lon_min, lon_max).
#     Si dem_array est fourni, les pixels marins sont exclus.
#     """
#     if threshold is None:
#         threshold = THRESHOLDS.get(hazard_type, 0.5)
#     min_pixels = 50 if hazard_type == "landslide" else 100

#     zones = get_zone_hotspots(
#         prob_map, transform, crs_epsg,
#         threshold=threshold, max_zones=max_zones,
#         min_pixels=min_pixels, bbox=bbox,
#         dem_array=dem_array,  # Le filtrage est déjà fait ici
#     )

#     if not zones:
#         return [], {"total_pixels": 0, "total_area_km2": 0,
#                     "n_zones": 0, "max_prob": 0, "hazard_type": hazard_type}

#     # ⬇️ NE PAS REFILTRER LES ZONES ICI
#     # Le filtrage DEM est déjà fait dans get_zone_hotspots

#     if do_geocoding:
#         zones = reverse_geocode_zones(zones, max_zones=max_zones)
    
#     zones = rank_zones_by_priority(zones, hazard_type)

#     return zones, {
#         "total_pixels":   sum(z["pixels"]   for z in zones),
#         "total_area_km2": round(sum(z["area_km2"] for z in zones), 4),
#         "n_zones":        len(zones),
#         "max_prob":       max(z["max_prob"] for z in zones),
#         "hazard_type":    hazard_type,
#         "top_zone":       zones[0]["display_name"] if zones else "—",
#     }


# def clear_geocode_cache():
#     """Vide le cache Nominatim."""
#     global _GEOCODE_CACHE
#     _GEOCODE_CACHE = {}
#     print("✅ Cache Nominatim vidé")
"""
geocoder.py — MHIA-VLM  (version corrigée)
==========================================
Corrections appliquées :
  ① Bug ligne tronquée : `lon, lat = transfo` → `transformer.transform(x, y)`
  ② offset='center' dans tous les appels à rasterio.transform.xy
  ③ pixels_to_gps : boucle explicite (plus de compréhension imbriquée fragile)
  ④ Sanity check coordonnées avant le filtre bbox
  ⑤ Log de l'emprise réelle du raster au démarrage de analyze_detections
  ⑥ Import manquant zoom/binary_opening déplacés en tête de fichier
"""

import math
import time

import numpy as np
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import xy as rasterio_xy
from rasterio.warp import transform_bounds as rasterio_transform_bounds
from scipy.ndimage import binary_opening, label, find_objects, zoom
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

# ── Seuils par défaut ──────────────────────────────────────────────────────────
THRESHOLDS = {
    "flood":     0.5,
    "landslide": 0.35,
}

# Emprise Algérie entière (lat_min, lat_max, lon_min, lon_max)
DEFAULT_BBOX = (19.0, 37.5, -8.7, 12.0)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers internes
# ══════════════════════════════════════════════════════════════════════════════

def _is_outside_bbox(lat: float, lon: float, bbox: tuple) -> bool:
    lat_min, lat_max, lon_min, lon_max = bbox
    return not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max)


def _try_nominatim(geocode_fn, lat: float, lon: float, language: str = "fr"):
    """
    Reverse-géocode (lat, lon) via Nominatim.
    Retourne (quartier, commune, wilaya, adresse_complète, road) ou None.
    """
    try:
        loc = geocode_fn(
            f"{lat:.5f}, {lon:.5f}",
            language=language,
            exactly_one=True,
            timeout=8,
        )
        if loc:
            addr = loc.raw.get("address", {})
            quartier = (
                addr.get("suburb")
                or addr.get("neighbourhood")
                or addr.get("hamlet")
                or addr.get("village")
                or addr.get("town")
                or addr.get("city_district")
                or addr.get("city")
                or None
            )
            commune = (
                addr.get("city_district")
                or addr.get("municipality")
                or addr.get("county")
                or addr.get("district")
                or addr.get("city")
                or None
            )
            wilaya = addr.get("state", "—")
            road = addr.get("road", "")
            if quartier or commune:
                return quartier, commune, wilaya, loc.address, road
    except Exception:
        time.sleep(0.5)
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Conversion pixel → GPS
# ══════════════════════════════════════════════════════════════════════════════

def pixels_to_gps(
    rows: np.ndarray,
    cols: np.ndarray,
    transform,
    crs_epsg: int,
) -> list[tuple[float, float]]:
    """
    Convertit des coordonnées pixel (row, col) en (lat, lon) WGS-84.

    Fix ② : offset='center' pour pointer le centre du pixel, pas son coin.
    Fix ③ : boucle explicite — plus de compréhension imbriquée fragile.
    """
    transformer = Transformer.from_crs(crs_epsg, 4326, always_xy=True)
    result: list[tuple[float, float]] = []

    for r, c in zip(rows, cols):
        # ① rasterio_xy retourne (x, y) dans le CRS source
        x, y = rasterio_xy(transform, int(r), int(c), offset="center")
        # ② transformer.transform retourne (lon, lat) quand always_xy=True
        lon, lat = transformer.transform(x, y)
        result.append((float(lat), float(lon)))

    return result


# ══════════════════════════════════════════════════════════════════════════════
# Détection des zones (composantes connexes)
# ══════════════════════════════════════════════════════════════════════════════

def get_zone_hotspots(
    prob_map: np.ndarray,
    transform,
    crs_epsg: int,
    threshold: float = 0.5,
    max_zones: int = 6,
    min_pixels: int = 100,
    bbox: tuple | None = None,
    dem_array: np.ndarray | None = None,
) -> list[dict]:
    """
    Identifie les zones de détection par composantes connexes.

    Paramètres
    ----------
    prob_map   : carte de probabilité 2D (H × W), valeurs ∈ [0, 1]
    transform  : affine transform rasterio (src.transform)
    crs_epsg   : EPSG du CRS source (ex. 32631 pour UTM zone 31N)
    threshold  : seuil de détection
    max_zones  : nombre maximum de zones retournées
    min_pixels : taille minimale d'une zone (pixels)
    bbox       : (lat_min, lat_max, lon_min, lon_max) — filtre géographique
    dem_array  : tableau DEM optionnel (même shape que prob_map après resize)
                 Les pixels avec DEM ≤ 5 m sont exclus (mer / plage)
    """
    if bbox is None:
        bbox = DEFAULT_BBOX

    # ── 1. Masque binaire ────────────────────────────────────────────────────
    if dem_array is not None:
        if dem_array.shape != prob_map.shape:
            h, w = prob_map.shape
            zh = h / dem_array.shape[0]
            zw = w / dem_array.shape[1]
            dem_resized = zoom(dem_array, (zh, zw), order=1)
        else:
            dem_resized = dem_array
        mask = (prob_map > threshold) & (dem_resized > 5)
        print(f"  🌊 Filtre DEM : {mask.sum():,} pixels terrestres conservés")
    else:
        mask = prob_map > threshold

    if mask.sum() == 0:
        return []

    # ── 2. Nettoyage morphologique ───────────────────────────────────────────
    mask = binary_opening(mask, structure=np.ones((3, 3)))
    labeled_arr, _ = label(mask)
    objects = find_objects(labeled_arr)

    # ── 3. Transformer CRS source → WGS-84 ──────────────────────────────────
    transformer = Transformer.from_crs(crs_epsg, 4326, always_xy=True)

    zones: list[dict] = []

    for i, slc in enumerate(objects, start=1):
        if slc is None:
            continue

        sub = labeled_arr[slc]
        component = sub == i
        px_count = int(component.sum())

        if px_count < min_pixels:
            continue

        # Coordonnées absolues des pixels de la composante
        rows_c, cols_c = np.where(component)
        rows_c = rows_c + slc[0].start
        cols_c = cols_c + slc[1].start

        # Centroïde en pixels
        c_row = int(rows_c.mean())
        c_col = int(cols_c.mean())

        # ── Fix ① + Fix ② ──────────────────────────────────────────────────
        x, y = rasterio_xy(transform, c_row, c_col, offset="center")
        lon, lat = transformer.transform(x, y)          # always_xy → (lon, lat)

        # ── Fix ④ : sanity check avant le filtre bbox ──────────────────────
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            print(
                f"  ⚠️  Zone {i} : coordonnées invalides "
                f"(lat={lat:.4f}, lon={lon:.4f}) — ignorée"
            )
            continue

        if _is_outside_bbox(lat, lon, bbox):
            print(
                f"  Zone {i} hors bbox "
                f"({lat:.4f}°N, {lon:.4f}°E) — ignorée"
            )
            continue

        zones.append(
            {
                "component_id":   i,
                "pixels":         px_count,
                "area_km2":       round(px_count * 0.0001, 4),
                "centroid_lat":   round(float(lat), 5),
                "centroid_lon":   round(float(lon), 5),
                "max_prob":       round(float(prob_map[rows_c, cols_c].max()), 4),
                "prob_mean":      round(float(prob_map[rows_c, cols_c].mean()), 4),
                "centroid_pixel": (c_row, c_col),
            }
        )

    # Tri : probabilité max × log(taille)
    zones.sort(
        key=lambda z: z["max_prob"] * math.log1p(z["pixels"]),
        reverse=True,
    )
    return zones[:max_zones]


# ══════════════════════════════════════════════════════════════════════════════
# Reverse geocoding (Nominatim)
# ══════════════════════════════════════════════════════════════════════════════

def reverse_geocode_zones(
    zones: list[dict],
    max_zones: int = 6,
    language: str = "fr",
) -> list[dict]:
    """Enrichit chaque zone avec son adresse Nominatim."""
    if not zones:
        return zones

    geolocator = Nominatim(user_agent="mhia_vlm_geocoder_v5")
    geocode_fn = RateLimiter(
        geolocator.reverse,
        min_delay_seconds=1.2,
        max_retries=3,
        error_wait_seconds=2.0,
    )

    enriched: list[dict] = []
    for zone in zones[:max_zones]:
        lat = zone["centroid_lat"]
        lon = zone["centroid_lon"]
        result = _try_nominatim(geocode_fn, lat, lon, language)

        if result:
            quartier, commune, wilaya, address, road = result
            if quartier and commune and quartier != commune:
                display_name = f"{quartier}, {commune}"
            elif quartier:
                display_name = quartier
            elif commune:
                display_name = commune
            else:
                display_name = f"{lat:.4f}°N, {lon:.4f}°E"
            zone.update(
                {
                    "address":      address,
                    "quartier":     quartier or "—",
                    "commune":      commune or "—",
                    "wilaya":       wilaya,
                    "road":         road,
                    "display_name": display_name,
                }
            )
        else:
            zone.update(
                {
                    "address":      f"{lat:.4f}°N, {lon:.4f}°E",
                    "quartier":     "—",
                    "commune":      "—",
                    "wilaya":       "—",
                    "road":         "",
                    "display_name": f"{lat:.4f}°N, {lon:.4f}°E",
                }
            )

        enriched.append(zone)

    return enriched


# ══════════════════════════════════════════════════════════════════════════════
# Priorité / sévérité
# ══════════════════════════════════════════════════════════════════════════════

def rank_zones_by_priority(
    zones: list[dict],
    hazard_type: str = "flood",
) -> list[dict]:
    """Calcule un score de priorité et attribue CRITIQUE / ÉLEVÉ / MODÉRÉ / FAIBLE."""
    if not zones:
        return []

    max_px   = max(z["pixels"]   for z in zones) or 1
    max_prob = max(z["prob_mean"] for z in zones) or 0.01

    for zone in zones:
        score = (
            0.6 * zone["pixels"]   / max_px
            + 0.4 * zone["prob_mean"] / max_prob
        )
        zone["priority_score"] = round(score, 3)

        if score >= 0.7:
            zone["priority"] = "CRITIQUE"
            zone["color"]    = "#ff4444"
        elif score >= 0.4:
            zone["priority"] = "ÉLEVÉ"
            zone["color"]    = "#ffaa00"
        elif score >= 0.2:
            zone["priority"] = "MODÉRÉ"
            zone["color"]    = "#00d4ff"
        else:
            zone["priority"] = "FAIBLE"
            zone["color"]    = "#00ff88"

    return sorted(zones, key=lambda x: x["priority_score"], reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline principal
# ══════════════════════════════════════════════════════════════════════════════

def analyze_detections(
    prob_map: np.ndarray,
    transform,
    crs_epsg: int,
    hazard_type: str = "flood",
    threshold: float | None = None,
    max_zones: int = 6,
    do_geocoding: bool = True,
    bbox: tuple | None = None,
    dem_array: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    """
    Pipeline complet : détection → géocodage → priorité.

    Paramètres
    ----------
    prob_map    : carte de probabilité 2D (H × W)
    transform   : affine transform rasterio (src.transform)
    crs_epsg    : EPSG du CRS source
    hazard_type : "flood" ou "landslide"
    threshold   : seuil (défaut selon hazard_type)
    max_zones   : nombre max de zones
    do_geocoding: activer le reverse geocoding Nominatim
    bbox        : (lat_min, lat_max, lon_min, lon_max)
    dem_array   : tableau DEM optionnel pour exclure la mer

    Retourne
    --------
    (zones, summary) où zones est la liste enrichie et summary un dict de stats
    """
    if threshold is None:
        threshold = THRESHOLDS.get(hazard_type, 0.5)

    min_pixels = 50 if hazard_type == "landslide" else 100

    # ── Fix ⑤ : log de l'emprise réelle du raster ───────────────────────────
    try:
        src_crs = CRS.from_epsg(crs_epsg)
        h, w = prob_map.shape
        # Calculer les bounds à partir de la transform affine
        left   = transform.c
        top    = transform.f
        right  = left + transform.a * w
        bottom = top  + transform.e * h
        bounds_wgs84 = rasterio_transform_bounds(
            src_crs, "EPSG:4326", left, bottom, right, top
        )
        print(
            f"  📍 Emprise raster : "
            f"lon [{bounds_wgs84[0]:.3f}°, {bounds_wgs84[2]:.3f}°]  "
            f"lat [{bounds_wgs84[1]:.3f}°, {bounds_wgs84[3]:.3f}°]"
        )
        # Avertissement si l'emprise ne couvre pas l'Algérie du Nord
        if not (2.0 <= bounds_wgs84[0] <= 9.0 and 35.0 <= bounds_wgs84[1] <= 38.0):
            print(
                "  ⚠️  L'emprise semble hors Algérie du Nord — "
                "vérifier l'export GEE ou le CRS"
            )
    except Exception as e:
        print(f"  ⚠️  Impossible de calculer l'emprise : {e}")

    # ── Détection des zones ──────────────────────────────────────────────────
    zones = get_zone_hotspots(
        prob_map,
        transform,
        crs_epsg,
        threshold=threshold,
        max_zones=max_zones,
        min_pixels=min_pixels,
        bbox=bbox,
        dem_array=dem_array,
    )

    if not zones:
        return [], {
            "total_pixels":  0,
            "total_area_km2": 0,
            "n_zones":       0,
            "max_prob":      0,
            "hazard_type":   hazard_type,
        }

    # ── Géocodage ────────────────────────────────────────────────────────────
    if do_geocoding:
        zones = reverse_geocode_zones(zones, max_zones=max_zones)

    # ── Priorité ─────────────────────────────────────────────────────────────
    zones = rank_zones_by_priority(zones, hazard_type)

    summary = {
        "total_pixels":   sum(z["pixels"]   for z in zones),
        "total_area_km2": round(sum(z["area_km2"] for z in zones), 4),
        "n_zones":        len(zones),
        "max_prob":       max(z["max_prob"] for z in zones),
        "hazard_type":    hazard_type,
        "top_zone":       zones[0]["display_name"] if zones else "—",
    }

    return zones, summary
