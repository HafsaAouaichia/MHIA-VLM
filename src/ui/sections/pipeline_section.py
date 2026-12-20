"""
Bloc pipeline — run_pipeline() déclenché par run_btn.
Cas supportés : flood | land (bolivhine) | souk_ahras | sidi_yahia | custom

CORRECTION v3 : Ordre correct des opérations
1. Détection flood
2. Masque marin (exclure la mer)
3. Geocoding (UNIQUEMENT pixels terrestres)
4. PINN (centroïde sur pixels terrestres)
"""
import os
import numpy as np
import streamlit as st
import rasterio
from scipy import ndimage

from src.data.data_loaders      import load_oct, load_nov, load_souk_ahras, load_sidi_yahia
from src.models.loaders         import (
    load_flood_model, load_land_model,
    load_pinn_flood, load_pinn_land,
)
from src.pipeline.detection     import infer, get_flood_stats, get_ls_stats, THR_LANDSLIDE
from src.pipeline.pinn_runner   import pinn_flood_run, pinn_land_run, extract_dem_value, _get_valid_dem_near
from src.pipeline.impact_stats  import get_impact_stats, get_hotspot_ranking
from src.utils.helpers          import auto_event_name

from src.data.data_loaders import load_oct, load_nov, load_souk_ahras, load_sidi_yahia, load_land_22

# ── Configuration par cas ─────────────────────────────────────────────────────
CASE_CONFIG = {
    "flood": {
        "geo_ref":    "data/MHIA_Algiers/algiers_s2_post.tif",
        "dem_path":   "data/MHIA_Algiers/dem_alger_utm31n.tif",
        "flood_thr":  0.50,
        "worldcover": True,
        "lat_min": 36.50, "lat_max": 36.90,
        "lon_min": 2.90,  "lon_max": 3.30,
    },

    "land": {
        "geo_ref":    "data/MHIA_Algiers_November_bolivhine/algiers_nov_s2_post.tif",
        "dem_path":   "data/MHIA_Algiers_November_bolivhine/algiers_nov_dem.tif",
        "flood_thr":  0.50,
        "worldcover": False,
        "lat_min": 36.75, "lat_max": 36.87,
        "lon_min": 2.95,  "lon_max": 3.09,
    },
    "souk_ahras": {
        "geo_ref":    "data/soukahras/soukahras_s2_post.tif",
        "dem_path":   "data/soukahras/soukahras_dem.tif",
        "flood_thr":  0.50,
        "worldcover": False,
        "lat_min": 35.80, "lat_max": 36.80,
        "lon_min": 7.20,  "lon_max": 8.60,
    },
    "sidi_yahia": {
        "geo_ref":    "data/TEST_DATA/birmourad_2021_s2_post.tif",
        "dem_path":   "data/TEST_DATA/birmourad_2021_dem.tif",
        "flood_thr":  0.50,
        "worldcover": False,
        "lat_min": 36.7000, "lat_max": 36.7900,
        "lon_min": 2.9500,  "lon_max": 3.0801,
    },
    "custom": {
        "geo_ref":    "data/MHIA_Algiers/algiers_s2_post.tif",
        "dem_path":   "data/MHIA_Algiers/algiers_dem_srtm.tif",
        "flood_thr":  0.50,
        "worldcover": True,
        "lat_min": 35.00, "lat_max": 38.00,
        "lon_min": 1.00,  "lon_max": 9.00,
    },
}


def _get_cfg(sz, is_custom):
    return CASE_CONFIG["custom"] if is_custom else CASE_CONFIG.get(sz, CASE_CONFIG["flood"])


def _window_mask(shape, tr, ep, cfg):
    """
    Masque booleen (True = dans la fenetre d'etude du cas, definie par cfg lat/lon).
    Applique aux cas predefinis pour que cartes, statistiques et zones portent sur la meme emprise.
    Les emprises sont rectangulaires en WGS84 ; la conversion vers le CRS du raster est faite sur
    les quatre coins (distorsion negligeable a cette echelle).
    """
    from pyproj import Transformer
    t = Transformer.from_crs(4326, ep or 32631, always_xy=True)
    xs, ys = zip(*[t.transform(lo, la) for la in (cfg["lat_min"], cfg["lat_max"])
                                       for lo in (cfg["lon_min"], cfg["lon_max"])])
    h, w = shape
    cols = (np.arange(w) * tr.a + tr.c + tr.a / 2)
    rows = (np.arange(h) * tr.e + tr.f + tr.e / 2)
    in_x = (cols >= min(xs)) & (cols <= max(xs))
    in_y = (rows >= min(ys)) & (rows <= max(ys))
    return in_y[:, None] & in_x[None, :]


def _filter_onshore(zones, cfg):
    """Supprime les zones hors bbox du cas."""
    filtered = [
        z for z in zones
        if (cfg["lat_min"] <= z.get("centroid_lat", 0) <= cfg["lat_max"]
            and cfg["lon_min"] <= z.get("centroid_lon", 0) <= cfg["lon_max"])
    ]
    removed = len(zones) - len(filtered)
    if removed:
        print(f"  Filtre géo : {removed} zone(s) hors bbox supprimée(s)")
    return filtered


def _load_dem(cfg, is_custom, target_shape=None):
    """
    Charge le DEM et le redimensionne si nécessaire.
    IMPORTANT : recalcule le transform proportionnellement au redimensionnement
    pour garder la cohérence row/col dans pinn_runner.
    """
    if is_custom and st.session_state.get("custom_dem") is not None:
        dem       = st.session_state["custom_dem"]
        transform = st.session_state.get("custom_dem_transform")
        dem, transform = _resize_dem_and_transform(dem, transform, target_shape)
        return dem, transform

    dem_path = cfg["dem_path"]
    if not os.path.exists(dem_path):
        dem_path = "data/MHIA_Algiers/algiers_dem_srtm.tif"
        if not os.path.exists(dem_path):
            dem_path = "data/MHIA_Algiers/algiers_dem.tif"
        print(f"  DEM fallback → {dem_path}")

    with rasterio.open(dem_path) as s:
        dem       = s.read(1).astype(np.float32)
        transform = s.transform

    dem, transform = _resize_dem_and_transform(dem, transform, target_shape)
    return dem, transform


def _resize_dem_and_transform(dem, transform, target_shape):
    """
    Redimensionne le DEM ET recalcule le transform pour rester cohérent.
    """
    if not target_shape or dem.shape == target_shape:
        return dem, transform

    from scipy.ndimage import zoom
    h, w  = target_shape
    zh    = h / dem.shape[0]
    zw    = w / dem.shape[1]
    dem_r = zoom(dem, (zh, zw), order=1)

    from rasterio.transform import Affine
    new_transform = Affine(
        transform.a / zw, transform.b, transform.c,
        transform.d, transform.e / zh, transform.f,
    )
    print(f"   DEM redimensionné: {dem.shape} → {dem_r.shape} (transform recalculé)")
    return dem_r, new_transform


def get_marine_mask(shape, transform, epsg, dem_path="data/MHIA_Algiers/dem_alger_utm31n.tif", threshold=5):
    """Crée un masque des zones marines (DEM <= threshold)."""
    import rasterio
    import numpy as np
    from scipy.ndimage import zoom
    
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
    
    if dem.shape != shape:
        h, w = shape
        zh, zw = h / dem.shape[0], w / dem.shape[1]
        dem = zoom(dem, (zh, zw), order=1)
    
    return dem > threshold  # True = terrestre, False = mer


def _marine_mask_scene(dem_array, shape, threshold=5):
    """
    Masque terre/mer calcule avec le MNT de CETTE scene (dem_array, deja aligne sur la grille de la scene).
    True = terre (MNT > seuil). Remplace l'ancien masque qui lisait toujours le MNT d'Alger.
    """
    from scipy.ndimage import zoom
    dem = np.asarray(dem_array, dtype=np.float32)
    if dem.shape != tuple(shape):
        dem = zoom(dem, (shape[0] / dem.shape[0], shape[1] / dem.shape[1]), order=1)
    return dem > threshold


def _permanent_water_mask(cfg, shape):
    """
    Masque d'eau permanente (JRC Global Surface Water, saisonnalite = 12 mois), aligne sur la grille de la scene.
    Le fichier est produit par src/data/make_jrc_water.py. Retourne None s'il n'existe pas.
    """
    path = os.path.join(os.path.dirname(cfg["geo_ref"]), "jrc_permanent_water.tif")
    if not os.path.exists(path):
        print(f"  Eau permanente : fichier absent ({path}), masque non applique")
        return None
    with rasterio.open(path) as s:
        pw = s.read(1)
    if pw.shape != tuple(shape):
        from scipy.ndimage import zoom
        pw = zoom(pw, (shape[0] / pw.shape[0], shape[1] / pw.shape[1]), order=0)
    return pw > 0


def _determine_event_type(flood_px, land_px, flood_prob_max, land_prob_max,
                           flood_h_max, landslide_fs, sz="flood"):
    """
    Regle unique de type d'evenement, identique pour toutes les scenes.
    Un alea est confirme par la segmentation : probabilite max > 0.6 ET nombre de pixels suffisant
      inondation : plus de 1 000 pixels ; glissement : plus de 200 pixels.
    Les modules physiques (PINN) ne decident pas : ils corroborent (hauteur d'eau de scenario > 0.03 m ; FS < 1.5)
    et sont journalises. Les deux confirmes -> compound_hazard ; sinon l'alea confirme ; sinon no_confirmed_event (aucun alea confirme ; pas de type par defaut).
    """
    flood_confirmed = (flood_px > 1000) and (flood_prob_max > 0.60)
    ls_confirmed    = (land_px > 200) and (land_prob_max > 0.60)
    flood_phys_ok = flood_h_max is not None and flood_h_max > 0.03
    ls_phys_ok    = landslide_fs is not None and landslide_fs < 1.5
    print(f"  Event classification : flood confirmed={flood_confirmed} (physique corrobore={flood_phys_ok}) | "
          f"landslide confirmed={ls_confirmed} (physique corrobore={ls_phys_ok})")
    if flood_confirmed and ls_confirmed:
        return "compound_hazard"
    if ls_confirmed:
        return "landslide"
    if flood_confirmed:
        return "flash_flood"
    return "no_confirmed_event"


def run_pipeline():
    """Lance le pipeline complet S0→S5 avec l'ordre correct."""
    sz        = st.session_state.study_zone
    is_custom = st.session_state.custom_ready
    cfg       = _get_cfg(sz, is_custom)

    print(f"\n{'='*55}")
    print(f"PIPELINE — sz={sz!r}  custom={is_custom}")
    print(f"{'='*55}")

    # ── S0 Chargement données ─────────────────────────────────────────
    # if is_custom:
    #     patches = st.session_state["custom_patches"]
    #     coords  = st.session_state["custom_coords"]
    #     shape   = st.session_state["custom_shape"]
    #     rgb     = None
    # elif sz == "flood":
    #     patches, coords, rgb = load_oct()
    #     shape = (4442, 3583)
    # elif sz == "souk_ahras":
    #     patches, coords, rgb, shape = load_souk_ahras()
    # elif sz == "sidi_yahia":
    #     result = load_sidi_yahia()
    #     if result[0] is None:
    #         st.error("Patches Sidi Yahia non trouvés. Lancez preprocess_birmourad.py.")
    #         st.stop()
    #     patches, coords, rgb, shape = result
    # else:  # land — Bolivhine Nov 2021
    #     patches, coords, rgb = load_nov()
    #     shape = (778, 893)
    #     if patches is None:
    #         st.error("Patches Bolivhine non trouvés. Lancez preprocess_bolivhine.py.")
    #         st.stop()

    # ── S0 Chargement données ─────────────────────────────────────────
    if is_custom:
        patches = st.session_state["custom_patches"]
        coords  = st.session_state["custom_coords"]
        shape   = st.session_state["custom_shape"]
        rgb     = None
    elif sz == "flood":
        patches, coords, rgb = load_oct()
        shape = (4442, 3583)
    elif sz == "souk_ahras":
        patches, coords, rgb, shape = load_souk_ahras()
    elif sz == "sidi_yahia":
        result = load_sidi_yahia()
        if result[0] is None:
            st.error("Patches Sidi Yahia non trouvés. Lancez preprocess_birmourad.py.")
            st.stop()
        patches, coords, rgb, shape = result
    elif sz == "land":
        # ⬇️ UTILISER load_land_22() POUR LES PATCHES 22 BANDES
        from src.data.data_loaders import load_land_22
        result = load_land_22()
        if result[0] is None:
            # Fallback sur load_nov()
            patches, coords, rgb = load_nov()
            shape = (778, 893)
            print("⚠️ Fallback: load_nov() utilisé")
            if patches is None:
                st.error("Patches Bolivhine non trouvés.")
                st.stop()
        else:
            patches, coords, rgb, shape = result
            print(f"✅ Patches 22 bandes chargés pour land: shape={shape}")
    else:  # fallback générique
        patches, coords, rgb = load_nov()
        shape = (778, 893)
        if patches is None:
            st.error("Patches non trouvés.")
            st.stop()

    # ── S1 Flood detection ────────────────────────────────────────────
    with st.spinner("🌊 S1 · Flood detection…"):
        st.session_state.pipeline_step = 1
        prob, fmap = infer(
            load_flood_model(), patches, coords, shape,
            thr=cfg["flood_thr"],
        )
        fs = get_flood_stats(fmap, prob)
        st.session_state.update({
            "prob_map": prob, "flood_map": fmap,
            "flood_stats": fs, "rgb": rgb, "flood_done": True,
        })

    # ── Géo-référence ──────────────────────────────────────────────────
    tr, ep = None, None
    dem_array, dem_transform = None, None
    
    try:
        geo_ref = cfg["geo_ref"]
        if is_custom and st.session_state.get("custom_transform"):
            tr = st.session_state["custom_transform"]
            ep = st.session_state.get("custom_epsg", 32631)
        elif os.path.exists(geo_ref):
            with rasterio.open(geo_ref) as s:
                tr, ep = s.transform, s.crs.to_epsg()
        else:
            print(f"⚠ GeoRef non trouvé: {geo_ref}")

        # ── Charger le DEM une seule fois ──────────────────────────────
        if tr is not None:
            dem_array, dem_transform = _load_dem(cfg, is_custom, target_shape=prob.shape)
            # ⬇️ Stocker dem_transform dans session_state pour l'utiliser plus tard
            st.session_state["dem_transform"] = dem_transform
            print(f"  DEM chargé: shape={dem_array.shape}")
    except Exception as e:
        print(f"GeoRef/DEM error: {e}")

    # ── 🔧 ÉTAPE 2 : MASQUE MARIN (IMMÉDIATEMENT APRÈS LA DÉTECTION) ──
    if tr is not None and dem_array is not None:
        marine_mask = _marine_mask_scene(dem_array, prob.shape, threshold=5)
        
        # ⬇️ APPLIQUER LE MASQUE SUR prob_map
        prob_original = prob.copy()
        prob[~marine_mask] = 0
        if not is_custom and tr is not None:
            wm = _window_mask(prob.shape, tr, ep, cfg)
            prob[~wm] = 0
            print(f"  🗺️ Fenêtre d'étude du cas appliquée : {int(wm.sum()):,} pixels")
        
        # ⬇️ RECALCULER flood_map
        fmap = (prob > cfg["flood_thr"]).astype(np.uint8)
        fs = get_flood_stats(fmap, prob)
        
        st.session_state["prob_map"] = prob
        st.session_state["flood_map"] = fmap
        st.session_state["flood_stats"] = fs
        
        # Eau permanente exclue de l'inondation, avant la regle d'evenement
        _pw = None if is_custom else _permanent_water_mask(cfg, prob.shape)
        if _pw is not None:
            n_pw = int(((prob > cfg["flood_thr"]) & _pw).sum())
            prob[_pw] = 0
            fmap = (prob > cfg["flood_thr"]).astype(np.uint8)
            fs = get_flood_stats(fmap, prob)
            st.session_state.update({"prob_map": prob, "flood_map": fmap, "flood_stats": fs,
                                     "permanent_water_removed_px": n_pw})
            print(f"  Eau permanente : {n_pw:,} pixels d'inondation retires (JRC, 12 mois)")

        pixels_terrestres = marine_mask.sum()
        pixels_supprimes = prob_original.size - pixels_terrestres
        print(f"  🌊 Masque marin appliqué: {pixels_terrestres:,} pixels terrestres conservés")
        print(f"  🌊 {pixels_supprimes:,} pixels marins supprimés")

    # # ── ÉTAPE 3 : GEOCODING (UNIQUEMENT SUR PIXELS TERRESTRES) ──────────
    # with st.spinner("📍 Geocoding flood zones…"):
    #     try:
    #         if tr is not None and dem_array is not None:
    #             from src.geo.geocoder import analyze_detections
    #             from pyproj import Transformer
                
    #             bbox = (cfg["lat_min"], cfg["lat_max"],
    #                     cfg["lon_min"], cfg["lon_max"])
                
    #             fz, _ = analyze_detections(
    #                 prob, tr, ep, hazard_type="flood",
    #                 threshold=cfg["flood_thr"], max_zones=10,
    #                 do_geocoding=True, bbox=bbox,
    #                 dem_array=dem_array,
    #             )
    #             fz = _filter_onshore(fz, cfg)
                
    #             # ⬇️ FILTRER LES ZONES AVEC DEM > 0
    #             filtered_zones = []
    #             if dem_transform is not None:
    #                 tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                    
    #                 for zone in fz:
    #                     lat = zone.get("centroid_lat", 0)
    #                     lon = zone.get("centroid_lon", 0)
                        
    #                     # Vérifier le DEM à ce point
    #                     x_m, y_m = tr_utm.transform(lon, lat)
    #                     dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                        
    #                     if dem_val > 0:
    #                         zone["dem_value"] = round(dem_val, 1)
    #                         filtered_zones.append(zone)
    #                         print(f"  ✅ Zone OK: {zone.get('display_name', 'Zone')} → DEM={dem_val:.1f}m")
    #                     else:
    #                         # Chercher le pixel terrestre le plus proche
    #                         dem_val, x_new, y_new, dist = _get_valid_dem_near(
    #                             dem_array, x_m, y_m, dem_transform, max_radius_px=100
    #                         )
    #                         if dem_val is not None and dem_val > 0:
    #                             # Mettre à jour les coordonnées
    #                             lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
    #                             zone["centroid_lat"] = round(lat, 5)
    #                             zone["centroid_lon"] = round(lon, 5)
    #                             zone["dem_value"] = round(dem_val, 1)
    #                             zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
    #                             filtered_zones.append(zone)
    #                             print(f"  ✅ Zone corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
    #                         else:
    #                             print(f"  ⚠️ Zone ignorée (DEM=0): {zone.get('display_name', 'Zone')}")
                    
    #                 st.session_state["flood_zones"] = filtered_zones[:6]
    #                 print(f"  📍 Flood zones: {len(filtered_zones)} zones terrestres (filtrées)")
    #             else:
    #                 st.session_state["flood_zones"] = fz[:6]
    #         else:
    #             st.session_state["flood_zones"] = []
    #     except Exception as e:
    #         print(f"Geocoding flood error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         st.session_state["flood_zones"] = []

    # ── ÉTAPE 3 : GEOCODING (UNIQUEMENT SUR PIXELS TERRESTRES) ──────────
    # with st.spinner("📍 Geocoding flood zones…"):
    #     try:
    #         if tr is not None and dem_array is not None:
    #             from src.geo.geocoder import analyze_detections
    #             from pyproj import Transformer
    #             from rasterio.warp import transform_bounds
                
    #             # ⬇️ DÉTERMINER LA BBOX ET LE TRANSFORM
    #             if is_custom:
    #                 # Mode custom : bbox auto-détectée depuis le raster
    #                 with rasterio.open(geo_ref) as src:
    #                     bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
    #                     # Ajouter une marge de 5% pour éviter de couper les zones en bordure
    #                     lat_margin = (bounds[3] - bounds[1]) * 0.05
    #                     lon_margin = (bounds[2] - bounds[0]) * 0.05
    #                     bbox = (
    #                         bounds[1] - lat_margin,  # lat_min
    #                         bounds[3] + lat_margin,  # lat_max
    #                         bounds[0] - lon_margin,  # lon_min
    #                         bounds[2] + lon_margin,  # lon_max
    #                     )
    #                     print(f"  📍 Bbox auto-détectée (custom): lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
    #                 # ⬇️ Pour le geocoding, utiliser le transform du raster (tr) pas celui du DEM
    #                 transform_for_geocoding = tr
    #             else:
    #                 # Cas prédéfinis : bbox de CASE_CONFIG
    #                 bbox = (cfg["lat_min"], cfg["lat_max"],
    #                         cfg["lon_min"], cfg["lon_max"])
    #                 transform_for_geocoding = tr  # identique
                
    #             fz, _ = analyze_detections(
    #                 prob, 
    #                 transform_for_geocoding,  # ← Utiliser le bon transform
    #                 ep, 
    #                 hazard_type="flood",
    #                 threshold=cfg["flood_thr"], 
    #                 max_zones=10,
    #                 do_geocoding=True, 
    #                 bbox=bbox,
    #                 dem_array=dem_array,
    #             )
    #             fz = _filter_onshore(fz, cfg)
                
    #             # ⬇️ FILTRER LES ZONES AVEC DEM > 0
    #             filtered_zones = []
    #             if dem_transform is not None:
    #                 tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                    
    #                 for zone in fz:
    #                     lat = zone.get("centroid_lat", 0)
    #                     lon = zone.get("centroid_lon", 0)
                        
    #                     # Vérifier le DEM à ce point
    #                     x_m, y_m = tr_utm.transform(lon, lat)
    #                     dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                        
    #                     if dem_val > 0:
    #                         zone["dem_value"] = round(dem_val, 1)
    #                         filtered_zones.append(zone)
    #                         print(f"  ✅ Zone OK: {zone.get('display_name', 'Zone')} → DEM={dem_val:.1f}m")
    #                     else:
    #                         # Chercher le pixel terrestre le plus proche
    #                         dem_val, x_new, y_new, dist = _get_valid_dem_near(
    #                             dem_array, x_m, y_m, dem_transform, max_radius_px=200
    #                         )
    #                         if dem_val is not None and dem_val > 0:
    #                             # Mettre à jour les coordonnées
    #                             lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
    #                             zone["centroid_lat"] = round(lat, 5)
    #                             zone["centroid_lon"] = round(lon, 5)
    #                             zone["dem_value"] = round(dem_val, 1)
    #                             zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
    #                             filtered_zones.append(zone)
    #                             print(f"  ✅ Zone corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
    #                         else:
    #                             print(f"  ⚠️ Zone ignorée (DEM=0): {zone.get('display_name', 'Zone')}")
                    
    #                 st.session_state["flood_zones"] = filtered_zones[:6]
    #                 print(f"  📍 Flood zones: {len(filtered_zones)} zones terrestres (filtrées)")
    #             else:
    #                 st.session_state["flood_zones"] = fz[:6]
    #         else:
    #             st.session_state["flood_zones"] = []
    #     except Exception as e:
    #         print(f"Geocoding flood error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         st.session_state["flood_zones"] = []
# # ── ÉTAPE 3 : GEOCODING (UNIQUEMENT SUR PIXELS TERRESTRES) ──────────
#     with st.spinner("📍 Geocoding flood zones…"):
#         try:
#             if tr is not None and dem_array is not None:
#                 from src.geo.geocoder import analyze_detections
#                 from pyproj import Transformer
#                 from rasterio.warp import transform_bounds
                
#                 # ⬇️ DÉTERMINER LA BBOX
#                 if is_custom:
#                     # ⬇️ Mode custom : utiliser le raster chargé par l'utilisateur pour la bbox
#                     custom_raster_path = None
                    
#                     # Priorité : S2 post > S1 post > S1 pre > DEM > geo_ref par défaut
#                     if st.session_state.get("s2_post") is not None:
#                         # S2 post est chargé (mode multispectral ou full)
#                         custom_raster_path = st.session_state["s2_post"]
#                         print(f"  📍 Utilisation de S2 post pour la bbox")
#                     elif st.session_state.get("s1_post") is not None:
#                         # S1 post est chargé (mode SAR-only ou full)
#                         custom_raster_path = st.session_state["s1_post"]
#                         print(f"  📍 Utilisation de S1 post pour la bbox")
#                     elif st.session_state.get("s1_pre") is not None:
#                         custom_raster_path = st.session_state["s1_pre"]
#                         print(f"  📍 Utilisation de S1 pre pour la bbox")
#                     elif st.session_state.get("custom_dem") is not None:
#                         custom_raster_path = st.session_state["custom_dem"]
#                         print(f"  📍 Utilisation du DEM pour la bbox")
                    
#                     if custom_raster_path and os.path.exists(custom_raster_path):
#                         with rasterio.open(custom_raster_path) as src:
#                             bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
#                             # Ajouter une marge de 5% pour éviter de couper les zones en bordure
#                             lat_margin = (bounds[3] - bounds[1]) * 0.05
#                             lon_margin = (bounds[2] - bounds[0]) * 0.05
#                             bbox = (
#                                 bounds[1] - lat_margin,  # lat_min
#                                 bounds[3] + lat_margin,  # lat_max
#                                 bounds[0] - lon_margin,  # lon_min
#                                 bounds[2] + lon_margin,  # lon_max
#                             )
#                             print(f"  📍 Bbox auto-détectée (custom): lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
#                     else:
#                         # Fallback : utiliser geo_ref (algiers_s2_post.tif)
#                         with rasterio.open(geo_ref) as src:
#                             bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
#                             bbox = (bounds[1], bounds[3], bounds[0], bounds[2])
#                             print(f"  📍 Bbox depuis geo_ref (fallback): lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
                    
#                     # ⬇️ Pour le geocoding, utiliser le transform du raster (tr)
#                     transform_for_geocoding = tr
#                 else:
#                     # Cas prédéfinis : bbox de CASE_CONFIG
#                     bbox = (cfg["lat_min"], cfg["lat_max"],
#                             cfg["lon_min"], cfg["lon_max"])
#                     transform_for_geocoding = tr
                
#                 fz, _ = analyze_detections(
#                     prob, 
#                     transform_for_geocoding,
#                     ep, 
#                     hazard_type="flood",
#                     threshold=cfg["flood_thr"], 
#                     max_zones=10,
#                     do_geocoding=True, 
#                     bbox=bbox,
#                     dem_array=dem_array,
#                 )
                
#                 # ⬇️ FILTRAGE avec la bonne bbox
#                 if is_custom:
#                     fz = _filter_onshore(fz, {"lat_min": bbox[0], "lat_max": bbox[1], "lon_min": bbox[2], "lon_max": bbox[3]})
#                 else:
#                     fz = _filter_onshore(fz, cfg)
                
#                 # ⬇️ FILTRER LES ZONES AVEC DEM > 0
#                 filtered_zones = []
#                 if dem_transform is not None:
#                     tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                    
#                     for zone in fz:
#                         lat = zone.get("centroid_lat", 0)
#                         lon = zone.get("centroid_lon", 0)
                        
#                         # Vérifier le DEM à ce point
#                         x_m, y_m = tr_utm.transform(lon, lat)
#                         dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                        
#                         if dem_val > 0:
#                             zone["dem_value"] = round(dem_val, 1)
#                             filtered_zones.append(zone)
#                             print(f"  ✅ Zone OK: {zone.get('display_name', 'Zone')} → DEM={dem_val:.1f}m")
#                         else:
#                             # Chercher le pixel terrestre le plus proche
#                             dem_val, x_new, y_new, dist = _get_valid_dem_near(
#                                 dem_array, x_m, y_m, dem_transform, max_radius_px=200
#                             )
#                             if dem_val is not None and dem_val > 0:
#                                 # Mettre à jour les coordonnées
#                                 lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
#                                 zone["centroid_lat"] = round(lat, 5)
#                                 zone["centroid_lon"] = round(lon, 5)
#                                 zone["dem_value"] = round(dem_val, 1)
#                                 zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
#                                 filtered_zones.append(zone)
#                                 print(f"  ✅ Zone corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
#                             else:
#                                 print(f"  ⚠️ Zone ignorée (DEM=0): {zone.get('display_name', 'Zone')}")
                    
#                     st.session_state["flood_zones"] = filtered_zones[:6]
#                     print(f"  📍 Flood zones: {len(filtered_zones)} zones terrestres (filtrées)")
#                 else:
#                     st.session_state["flood_zones"] = fz[:6]
#             else:
#                 st.session_state["flood_zones"] = []
#         except Exception as e:
#             print(f"Geocoding flood error: {e}")
#             import traceback
#             traceback.print_exc()
#             st.session_state["flood_zones"] = []
# ── ÉTAPE 3 : GEOCODING (UNIQUEMENT SUR PIXELS TERRESTRES) ──────────
    # with st.spinner("📍 Geocoding flood zones…"):
    #     try:
    #         if tr is not None and dem_array is not None:
    #             from src.geo.geocoder import analyze_detections
    #             from pyproj import Transformer
    #             from rasterio.warp import transform_bounds
                
    #             # ⬇️ DÉTERMINER LA BBOX
    #             if is_custom:
    #                 # ⬇️ Mode custom : utiliser tr (transform du raster) pour calculer la bbox
    #                 # tr est le transform du raster chargé, toujours aligné avec prob_map
    #                 h, w = prob.shape  # shape de la carte de probabilité
                    
    #                 # Calculer les bounds en UTM à partir de tr
    #                 left = tr.c
    #                 top = tr.f
    #                 right = left + tr.a * w
    #                 bottom = top + tr.e * h
                    
    #                 # Convertir les bounds en WGS84 (lat/lon)
    #                 bounds_wgs84 = transform_bounds(ep, 'EPSG:4326', left, bottom, right, top)
                    
    #                 # Ajouter une marge de 5% pour éviter de couper les zones en bordure
    #                 lat_margin = (bounds_wgs84[3] - bounds_wgs84[1]) * 0.05
    #                 lon_margin = (bounds_wgs84[2] - bounds_wgs84[0]) * 0.05
                    
    #                 bbox = (
    #                     bounds_wgs84[1] - lat_margin,  # lat_min
    #                     bounds_wgs84[3] + lat_margin,  # lat_max
    #                     bounds_wgs84[0] - lon_margin,  # lon_min
    #                     bounds_wgs84[2] + lon_margin,  # lon_max
    #                 )
    #                 print(f"  📍 Bbox auto-détectée (custom) depuis tr: lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
                    
    #                 # ⬇️ Stocker la bbox pour l'utiliser dans le filtrage
    #                 custom_bbox = bbox
    #             else:
    #                 # Cas prédéfinis : bbox de CASE_CONFIG
    #                 bbox = (cfg["lat_min"], cfg["lat_max"],
    #                         cfg["lon_min"], cfg["lon_max"])
    #                 custom_bbox = None
                
    #             fz, _ = analyze_detections(
    #                 prob, 
    #                 tr,  # Utiliser le transform du raster
    #                 ep, 
    #                 hazard_type="flood",
    #                 threshold=cfg["flood_thr"], 
    #                 max_zones=10,
    #                 do_geocoding=True, 
    #                 bbox=bbox,
    #                 dem_array=dem_array,
    #             )
                
    #             # ⬇️ FILTRAGE avec la bonne bbox
    #             if is_custom and custom_bbox is not None:
    #                 fz = _filter_onshore(fz, {
    #                     "lat_min": custom_bbox[0], 
    #                     "lat_max": custom_bbox[1], 
    #                     "lon_min": custom_bbox[2], 
    #                     "lon_max": custom_bbox[3]
    #                 })
    #             else:
    #                 fz = _filter_onshore(fz, cfg)
                
    #             # ⬇️ FILTRER LES ZONES AVEC DEM > 0
    #             filtered_zones = []
    #             if dem_transform is not None:
    #                 tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                    
    #                 for zone in fz:
    #                     lat = zone.get("centroid_lat", 0)
    #                     lon = zone.get("centroid_lon", 0)
                        
    #                     # Vérifier le DEM à ce point
    #                     x_m, y_m = tr_utm.transform(lon, lat)
    #                     dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                        
    #                     if dem_val > 0:
    #                         zone["dem_value"] = round(dem_val, 1)
    #                         filtered_zones.append(zone)
    #                         print(f"  ✅ Zone OK: {zone.get('display_name', 'Zone')} → DEM={dem_val:.1f}m")
    #                     else:
    #                         # Chercher le pixel terrestre le plus proche
    #                         dem_val, x_new, y_new, dist = _get_valid_dem_near(
    #                             dem_array, x_m, y_m, dem_transform, max_radius_px=200
    #                         )
    #                         if dem_val is not None and dem_val > 0:
    #                             # Mettre à jour les coordonnées
    #                             lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
    #                             zone["centroid_lat"] = round(lat, 5)
    #                             zone["centroid_lon"] = round(lon, 5)
    #                             zone["dem_value"] = round(dem_val, 1)
    #                             zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
    #                             filtered_zones.append(zone)
    #                             print(f"  ✅ Zone corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
    #                         else:
    #                             print(f"  ⚠️ Zone ignorée (DEM=0): {zone.get('display_name', 'Zone')}")
                    
    #                 st.session_state["flood_zones"] = filtered_zones[:6]
    #                 print(f"  📍 Flood zones: {len(filtered_zones)} zones terrestres (filtrées)")
    #             else:
    #                 st.session_state["flood_zones"] = fz[:6]
    #         else:
    #             st.session_state["flood_zones"] = []
    #     except Exception as e:
    #         print(f"Geocoding flood error: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         st.session_state["flood_zones"] = []   
    # ── ÉTAPE 3 : GEOCODING (UNIQUEMENT SUR PIXELS TERRESTRES) ──────────
    with st.spinner("📍 Geocoding flood zones…"):
        try:
            if tr is not None and dem_array is not None:
                from src.geo.geocoder import analyze_detections
                from pyproj import Transformer
                from rasterio.warp import transform_bounds
                
                # ⬇️ DÉTERMINER LA BBOX
                if is_custom:
                    # Mode custom : bbox depuis tr
                    h, w = prob.shape
                    left = tr.c
                    top = tr.f
                    right = left + tr.a * w
                    bottom = top + tr.e * h
                    
                    bounds_wgs84 = transform_bounds(ep, 'EPSG:4326', left, bottom, right, top)
                    
                    lat_margin = (bounds_wgs84[3] - bounds_wgs84[1]) * 0.05
                    lon_margin = (bounds_wgs84[2] - bounds_wgs84[0]) * 0.05
                    
                    bbox = (
                        bounds_wgs84[1] - lat_margin,
                        bounds_wgs84[3] + lat_margin,
                        bounds_wgs84[0] - lon_margin,
                        bounds_wgs84[2] + lon_margin,
                    )
                    print(f"  📍 Bbox auto-détectée (custom): lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
                    custom_bbox = bbox
                else:
                    bbox = (cfg["lat_min"], cfg["lat_max"],
                            cfg["lon_min"], cfg["lon_max"])
                    custom_bbox = None
                
                fz, _ = analyze_detections(
                    prob, tr, ep, hazard_type="flood",
                    threshold=cfg["flood_thr"], max_zones=10,
                    do_geocoding=True, bbox=bbox,
                    dem_array=dem_array,
                )
                
                # ⬇️ FILTRAGE avec la bonne bbox
                if is_custom and custom_bbox is not None:
                    fz = _filter_onshore(fz, {
                        "lat_min": custom_bbox[0], 
                        "lat_max": custom_bbox[1], 
                        "lon_min": custom_bbox[2], 
                        "lon_max": custom_bbox[3]
                    })
                else:
                    fz = _filter_onshore(fz, cfg)
                
                # ⬇️ ⬇️ ⬇️ MODIFICATION ICI ⬇️ ⬇️ ⬇️
                # Pour le mode custom : PAS de filtrage DEM (le masque marin suffit)
                if is_custom:
                    # Garder toutes les zones (le masque marin a déjà filtré la mer)
                    st.session_state["flood_zones"] = fz[:6]
                    print(f"  📍 Flood zones: {len(fz)} zones (sans filtrage DEM - mode custom)")
                    print(f"  💡 Les zones sont affichées sans vérification DEM")
                else:
                    # Cas prédéfinis : filtrer avec DEM
                    filtered_zones = []
                    if dem_transform is not None:
                        tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                        
                        for zone in fz:
                            lat = zone.get("centroid_lat", 0)
                            lon = zone.get("centroid_lon", 0)
                            
                            x_m, y_m = tr_utm.transform(lon, lat)
                            dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                            
                            if dem_val > 0:
                                zone["dem_value"] = round(dem_val, 1)
                                filtered_zones.append(zone)
                                print(f"  ✅ Zone OK: {zone.get('display_name', 'Zone')} → DEM={dem_val:.1f}m")
                            else:
                                dem_val, x_new, y_new, dist = _get_valid_dem_near(
                                    dem_array, x_m, y_m, dem_transform, max_radius_px=200
                                )
                                if dem_val is not None and dem_val > 0:
                                    lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
                                    zone["centroid_lat"] = round(lat, 5)
                                    zone["centroid_lon"] = round(lon, 5)
                                    zone["dem_value"] = round(dem_val, 1)
                                    zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
                                    filtered_zones.append(zone)
                                    print(f"  ✅ Zone corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
                                else:
                                    print(f"  ⚠️ Zone ignorée (DEM=0): {zone.get('display_name', 'Zone')}")
                        
                        st.session_state["flood_zones"] = filtered_zones[:6]
                        print(f"  📍 Flood zones: {len(filtered_zones)} zones terrestres (filtrées)")
                    else:
                        st.session_state["flood_zones"] = fz[:6]
            else:
                st.session_state["flood_zones"] = []
        except Exception as e:
            print(f"Geocoding flood error: {e}")
            import traceback
            traceback.print_exc()
            st.session_state["flood_zones"] = []
    # ── S2 Landslide detection ────────────────────────────────────────
    with st.spinner("⛰️ S2 · Landslide detection…"):
        st.session_state.pipeline_step = 2

        thr_ls     = THR_LANDSLIDE   # 0.35
        ckpt_ls    = "outputs/best_segformer_landslide_v3_adainit.pt"
        land_model = load_land_model(ckpt_ls)
        st.session_state["_land_ckpt_used"] = os.path.basename(ckpt_ls)

        lprob, lmap = infer(land_model, patches, coords, shape, thr=thr_ls)
        print(f"LS PROB: max={lprob.max():.4f} "
              f">0.35={int((lprob>0.35).sum())} "
              f">0.50={int((lprob>0.50).sum())} px_total={lprob.size:,}")

        # ⬇️ APPLIQUER LE MASQUE MARIN SUR LS AUSSI
        if tr is not None and dem_array is not None:
            marine_mask = _marine_mask_scene(dem_array, lprob.shape, threshold=5)
            lprob[~marine_mask] = 0
            if not is_custom:
                lprob[~_window_mask(lprob.shape, tr, ep, cfg)] = 0
            lmap = (lprob > thr_ls).astype(np.uint8)
            print(f"  🌊 Masque marin LS: {marine_mask.sum():,} pixels terrestres")

        lab, _   = ndimage.label(lmap)
        min_comp = 50 if sz in ("land", "souk_ahras", "sidi_yahia") else 100
        sizes    = np.bincount(lab.ravel())
        small    = sizes < min_comp
        small[0] = False
        lmap[small[lab]] = 0

        # ⬇️ FALLBACK LS : seuil augmenté de 0.01 → 0.25
        if lmap.sum() == 0 and float(lprob.max()) > 0.25:
            dyn_thr = max(0.25, float(np.percentile(lprob[lprob > 0], 95)) if (lprob > 0).any() else 0.25)
            lmap = (lprob >= dyn_thr).astype(np.uint8)
            print(f"Fallback LS: thr={dyn_thr:.4f} px={lmap.sum()}")

        lst = get_ls_stats(lmap, lprob)
        os.makedirs("outputs/cache", exist_ok=True)
        np.save(f"outputs/cache/landslide_mask_{sz}.npy", lmap)
        st.session_state.update({
            "landslide_prob": lprob, "landslide_map": lmap,
            "landslide_stats": lst,  "landslide_done": True,
            "_lmap_real": lmap,
        })

    # ── Geocoding landslide zones ─────────────────────────────────────
    # with st.spinner("📍 Geocoding landslide zones…"):
    #     try:
    #         if lprob.max() > 0.01 and tr is not None and dem_array is not None:
    #             from src.geo.geocoder import analyze_detections
    #             from pyproj import Transformer
                
    #             bbox = (cfg["lat_min"], cfg["lat_max"],
    #                     cfg["lon_min"], cfg["lon_max"])
    #             lz, _ = analyze_detections(
    #                 lprob, tr, ep, hazard_type="landslide",
    #                 threshold=thr_ls, max_zones=10,
    #                 do_geocoding=True, bbox=bbox,
    #                 dem_array=dem_array,
    #             )
    #             lz = _filter_onshore(lz, cfg)
                
    #             # ⬇️ FILTRER LES ZONES LS AVEC DEM > 0
    #             filtered_ls_zones = []
    #             if dem_transform is not None:
    #                 tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                    
    #                 for zone in lz:
    #                     lat = zone.get("centroid_lat", 0)
    #                     lon = zone.get("centroid_lon", 0)
    #                     x_m, y_m = tr_utm.transform(lon, lat)
    #                     dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                        
    #                     if dem_val > 0:
    #                         zone["dem_value"] = round(dem_val, 1)
    #                         filtered_ls_zones.append(zone)
    #                     else:
    #                         dem_val, x_new, y_new, dist = _get_valid_dem_near(
    #                             dem_array, x_m, y_m, dem_transform, max_radius_px=100
    #                         )
    #                         if dem_val is not None and dem_val > 0:
    #                             lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
    #                             zone["centroid_lat"] = round(lat, 5)
    #                             zone["centroid_lon"] = round(lon, 5)
    #                             zone["dem_value"] = round(dem_val, 1)
    #                             zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
    #                             filtered_ls_zones.append(zone)
    #                             print(f"  ✅ Zone LS corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
                    
    #                 st.session_state["land_zones"] = filtered_ls_zones[:6]
    #                 print(f"  📍 Landslide zones: {len(filtered_ls_zones)} zones terrestres (filtrées)")
    #             else:
    #                 st.session_state["land_zones"] = lz[:6]
    #         else:
    #             st.session_state["land_zones"] = []
    #     except Exception as e:
    #         print(f"Geocoding land error: {e}")
    #         st.session_state["land_zones"] = []
# ── Geocoding landslide zones ─────────────────────────────────────
    with st.spinner("📍 Geocoding landslide zones…"):
        try:
            if lprob.max() > 0.01 and tr is not None and dem_array is not None:
                from src.geo.geocoder import analyze_detections
                from pyproj import Transformer
                from rasterio.warp import transform_bounds
                
                # ⬇️ DÉTERMINER LA BBOX (même logique que flood)
                if is_custom:
                    h, w = lprob.shape
                    left = tr.c
                    top = tr.f
                    right = left + tr.a * w
                    bottom = top + tr.e * h
                    
                    bounds_wgs84 = transform_bounds(ep, 'EPSG:4326', left, bottom, right, top)
                    
                    lat_margin = (bounds_wgs84[3] - bounds_wgs84[1]) * 0.05
                    lon_margin = (bounds_wgs84[2] - bounds_wgs84[0]) * 0.05
                    
                    bbox = (
                        bounds_wgs84[1] - lat_margin,
                        bounds_wgs84[3] + lat_margin,
                        bounds_wgs84[0] - lon_margin,
                        bounds_wgs84[2] + lon_margin,
                    )
                    print(f"  📍 Bbox auto-détectée (custom) pour LS: lat [{bbox[0]:.4f}, {bbox[1]:.4f}] lon [{bbox[2]:.4f}, {bbox[3]:.4f}]")
                    custom_bbox = bbox
                else:
                    bbox = (cfg["lat_min"], cfg["lat_max"],
                            cfg["lon_min"], cfg["lon_max"])
                    custom_bbox = None
                
                lz, _ = analyze_detections(
                    lprob, tr, ep, hazard_type="landslide",
                    threshold=thr_ls, max_zones=10,
                    do_geocoding=True, bbox=bbox,
                    dem_array=dem_array,
                )
                
                # ⬇️ FILTRAGE avec la bonne bbox
                if is_custom and custom_bbox is not None:
                    lz = _filter_onshore(lz, {
                        "lat_min": custom_bbox[0], 
                        "lat_max": custom_bbox[1], 
                        "lon_min": custom_bbox[2], 
                        "lon_max": custom_bbox[3]
                    })
                else:
                    lz = _filter_onshore(lz, cfg)
                
                # ⬇️ ⬇️ ⬇️ MODIFICATION ICI ⬇️ ⬇️ ⬇️
                # Pour le mode custom : PAS de filtrage DEM
                if is_custom:
                    # Garder toutes les zones LS
                    st.session_state["land_zones"] = lz[:6]
                    print(f"  📍 Landslide zones: {len(lz)} zones (sans filtrage DEM - mode custom)")
                else:
                    # Cas prédéfinis : filtrer avec DEM
                    filtered_ls_zones = []
                    if dem_transform is not None:
                        tr_utm = Transformer.from_crs(4326, ep or 32631, always_xy=True)
                        
                        for zone in lz:
                            lat = zone.get("centroid_lat", 0)
                            lon = zone.get("centroid_lon", 0)
                            x_m, y_m = tr_utm.transform(lon, lat)
                            dem_val = extract_dem_value(dem_array, x_m, y_m, dem_transform)
                            
                            if dem_val > 0:
                                zone["dem_value"] = round(dem_val, 1)
                                filtered_ls_zones.append(zone)
                            else:
                                dem_val, x_new, y_new, dist = _get_valid_dem_near(
                                    dem_array, x_m, y_m, dem_transform, max_radius_px=200
                                )
                                if dem_val is not None and dem_val > 0:
                                    lat, lon = tr_utm.transform(x_new, y_new, direction='INVERSE')
                                    zone["centroid_lat"] = round(lat, 5)
                                    zone["centroid_lon"] = round(lon, 5)
                                    zone["dem_value"] = round(dem_val, 1)
                                    zone["display_name"] = f"{zone.get('quartier', 'Zone')} (corrigé)"
                                    filtered_ls_zones.append(zone)
                                    print(f"  ✅ Zone LS corrigée: {zone['display_name']} → DEM={dem_val:.1f}m")
                        
                        st.session_state["land_zones"] = filtered_ls_zones[:6]
                        print(f"  📍 Landslide zones: {len(filtered_ls_zones)} zones terrestres (filtrées)")
                    else:
                        st.session_state["land_zones"] = lz[:6]
            else:
                st.session_state["land_zones"] = []
        except Exception as e:
            print(f"Geocoding land error: {e}")
            st.session_state["land_zones"] = []
    # ── WorldCover ────────────────────────────────────────────────────
    wc_arr = None
    if cfg["worldcover"]:
        with st.spinner("🌍 WorldCover weights…"):
            try:
                from src.data.worldcover_utils import (
                    get_worldcover_path, load_worldcover,
                    apply_flood_risk_weights, compute_worldcover_stats,
                )
                wc_path = get_worldcover_path()
                if wc_path:
                    wc_arr  = load_worldcover(wc_path, prob.shape)
                    prob_wc = apply_flood_risk_weights(prob, wc_arr)
                    fmap_wc = (prob_wc > 0.5).astype(np.uint8)
                    fs      = get_flood_stats(fmap_wc, prob_wc)
                    st.session_state.update({
                        "wc_stats":    compute_worldcover_stats(wc_arr),
                        "prob_map":    prob_wc,
                        "flood_map":   fmap_wc,
                        "flood_stats": fs,
                    })
                    prob = prob_wc
                    fmap = fmap_wc
            except Exception as e:
                print(f"WorldCover warning: {e}")
    else:
        print(f"WorldCover désactivé pour {sz}")

    # ── ÉTAPE 4 : PINN (centroïde sur pixels terrestres) ──────────────
    with st.spinner("⚡ S4 · PINN…"):
        st.session_state.pipeline_step = 4
        _fz = st.session_state.get("flood_zones", [])
        _lz = st.session_state.get("land_zones", [])

        # ⬇️ Utiliser dem_array déjà chargé (avec masque marin)
        pf = pinn_flood_run(
            load_pinn_flood(), flood_zones=_fz,
            transform=dem_transform, crs_epsg=ep, dem_array=dem_array,
        )
        pl = pinn_land_run(
            load_pinn_land(), land_zones=_lz,
            transform=dem_transform, crs_epsg=ep, dem_array=dem_array,
        )
        # Un resultat PINN n'existe que si une zone detectee ET un MNT valide ont fourni un point de calcul.
        # Sinon le calcul n'a pas ete fait : on ne conserve AUCUNE valeur par defaut.
        pf_ok = bool(pf.get("success")) and bool(pf.get("dem_available"))
        pl_ok = bool(pl.get("success")) and bool(pl.get("dem_available"))
        st.session_state["pinn_flood_status"] = "calcule" if pf_ok else "non calcule (aucune zone inondation ou MNT indisponible)"
        st.session_state["pinn_landslide_status"] = "calcule" if pl_ok else "non calcule (aucune zone glissement ou MNT indisponible)"
        if not pf_ok: print("PINN flood :", pf.get("error"))
        if not pl_ok: print("PINN landslide :", pl.get("error"))
        pf = pf if pf_ok else None
        pl = pl if pl_ok else None
        st.session_state.update({"pinn_flood": pf, "pinn_landslide": pl})
        print(f"PINN flood: {st.session_state['pinn_flood_status']} | "
              f"PINN landslide: {st.session_state['pinn_landslide_status']}")

    # ── S3 Disambiguation ─────────────────────────────────────────────
    with st.spinner("🔬 S3 · Disambiguation…"):
        st.session_state.pipeline_step = 3
        try:
            from src.disambiguation.multi_hazard_disambiguation import run_full_pipeline

            # ⬇️ Utiliser dem_array déjà chargé
            _, _, _, ds = run_full_pipeline(
                fmap,
                st.session_state["_lmap_real"],
                dem_array,  # ← DEM déjà chargé
                wc_array       = wc_arr,
                # PINN non calcule -> valeurs neutres (aucune hauteur d'eau, pente stable) pour l'arbitre
                flood_h_max    = pf["max_height_m"] if pf else 0.0,
                landslide_fs   = pl["fs"] if pl else 2.0,
                land_prob_max  = float(lprob.max()),
                flood_prob_max = float(prob.max()) if prob is not None else 0.0,
            )

            if ds:
                final_flood_px = ds["final"]["flood_px"]
                fs_cur = st.session_state.get("flood_stats") or {}
                if fs_cur:
                    total_px = fmap.shape[0] * fmap.shape[1]
                    fs_cur["flooded_pixels"]    = final_flood_px
                    fs_cur["flood_percentage"]  = round(final_flood_px / total_px * 100, 4)
                    fs_cur["affected_area_km2"] = round(final_flood_px * 0.0001, 2)
                    st.session_state["flood_stats"] = fs_cur

            st.session_state["disambig_stats"] = ds

        except Exception as e:
            print(f"Disambiguation error: {e}")
            import traceback; traceback.print_exc()
            st.session_state["disambig_stats"] = None

    # ── Classification event_type ─────────────────────────────────────
    event_type = _determine_event_type(
        flood_px       = int(fmap.sum()),
        land_px        = int(st.session_state["_lmap_real"].sum()),
        flood_prob_max = float(prob.max()) if prob is not None else 0.0,
        land_prob_max  = float(lprob.max()),
        flood_h_max    = pf["max_height_m"] if pf else None,
        landslide_fs   = pl["fs"] if pl else None,
        sz             = sz,
    )
    st.session_state["cascade_event_type"] = event_type

    # ── Filtrage zones LS ─────────────────────────────────────────────
    show_ls_zones = event_type in ("landslide", "compound_hazard")
    if not show_ls_zones:
        st.session_state["land_zones"] = []
        print(f"Event type: {event_type} → zones LS masquées")
    else:
        n = len(st.session_state.get("land_zones", []))
        print(f"Event type: {event_type} → zones LS affichées ({n})")

    # ── Impact stats ──────────────────────────────────────────────────
    with st.spinner("📊 Impact statistics…"):
        try:
            impact_stats = get_impact_stats(
                flood_mask=st.session_state.get("flood_map"),
                ls_mask=st.session_state.get("landslide_map"),
                wc_arr=wc_arr,
                prob_flood=st.session_state.get("prob_map"),
                prob_ls=st.session_state.get("landslide_prob"),
            )
            hotspots = get_hotspot_ranking(
                flood_zones=st.session_state.get("flood_zones", []),
                ls_zones=st.session_state.get("land_zones", []),
                wc_arr=wc_arr,
                max_zones=10,
            )
            st.session_state["impact_stats"] = impact_stats
            st.session_state["hotspots"]     = hotspots
        except Exception as e:
            print(f"Impact stats error: {e}")
            st.session_state["impact_stats"] = None
            st.session_state["hotspots"]     = []

    # ── Finalisation ──────────────────────────────────────────────────
    st.session_state.has_results   = True
    st.session_state["event_name"] = auto_event_name(sz)
    st.session_state["vlm_result"] = None
    st.rerun()
