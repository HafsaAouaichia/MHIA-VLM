# preprocess_land_bolivhine_patches.py
"""
Génère les patches pré-calculés pour Land/Bolivhine (Novembre 2021),
au même format que Sidi Yahia / Souk Ahras.
Utilise les fichiers recadrés ou originaux.
"""

import sys
sys.path.insert(0, '.')

import os
import json
import numpy as np
import rasterio
from scipy.ndimage import zoom

# Configuration
DATA_DIR = "data/MHIA_Algiers_November_bolivhine"  # Utiliser les fichiers recadrés
OUT_DIR = "data/land_bolivhine_patches"
PREFIX = "algiers_nov"
PATCH_SIZE = 128
STRIDE = 64
DELTA_CHANNELS = [3, 4, 15, 16, 17]  # delta_vv, delta_vh, delta_ndwi, delta_ndvi, delta_bsi


def resize_to(arr, target_h, target_w):
    """Redimensionne un array 3D (bands, h, w) à la taille cible"""
    _, h, w = arr.shape
    if h == target_h and w == target_w:
        return arr
    zh, zw = target_h / h, target_w / w
    return zoom(arr, (1, zh, zw), order=1).astype(np.float32)


def normalize(arr, is_delta=False):
    """Normalisation standard (z-score) pour les patches"""
    arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
    if is_delta:
        sigma = arr.std()
        return np.clip(arr / sigma, -5, 5).astype(np.float32) if sigma > 1e-6 else np.zeros_like(arr, dtype=np.float32)
    mu, sigma = arr.mean(), arr.std()
    return np.clip((arr - mu) / sigma, -5, 5).astype(np.float32) if sigma > 1e-6 else np.zeros_like(arr, dtype=np.float32)


def build_stack(s1_pre, s1_post, s2_pre, s2_post, dem):
    """
    Construit le stack de 22 bandes pour Land/Bolivhine
    """
    eps = 1e-6
    
    # ── Indices S2 ──────────────────────────────────────────────────────
    def ndwi(B03, B08):
        return np.where(B03 + B08 + eps > eps, (B03 - B08) / (B03 + B08 + eps), 0.0).astype(np.float32)
    
    def mndwi(B03, B11):
        return np.where(B03 + B11 + eps > eps, (B03 - B11) / (B03 + B11 + eps), 0.0).astype(np.float32)
    
    def ndvi(B08, B04):
        return np.where(B08 + B04 + eps > eps, (B08 - B04) / (B08 + B04 + eps), 0.0).astype(np.float32)
    
    def bsi(B11, B04, B08, B02):
        num = (B11 + B04) - (B08 + B02)
        den = (B11 + B04) + (B08 + B02) + eps
        return np.where(np.abs(den) > eps, num / den, 0.0).astype(np.float32)
    
    # ── Variables topographiques ──────────────────────────────────────
    def compute_slope(dem, res=10.0):
        dz_dx = np.gradient(dem, res, axis=1)
        dz_dy = np.gradient(dem, res, axis=0)
        return np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))).astype(np.float32)
    
    def compute_twi(dem, res=10.0):
        dz_dx = np.gradient(dem, res, axis=1)
        dz_dy = np.gradient(dem, res, axis=0)
        slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
        tan_beta = np.tan(slope_rad) + eps
        flow_acc = np.full_like(dem, res * res, dtype=np.float32)
        return np.log(flow_acc / tan_beta).astype(np.float32)
    
    def compute_curvature(dem, res=10.0):
        d2x = np.gradient(np.gradient(dem, res, axis=1), res, axis=1)
        d2y = np.gradient(np.gradient(dem, res, axis=0), res, axis=0)
        return (d2x + d2y).astype(np.float32)
    
    # ── SAR ────────────────────────────────────────────────────────────
    vv_pre, vh_pre = s1_pre[0], s1_pre[1]
    vv_post, vh_post = s1_post[0], s1_post[1]
    
    ratio_post = vv_post - vh_post
    delta_vv = vv_post - vv_pre
    delta_vh = vh_post - vh_pre
    
    # ── S2 ─────────────────────────────────────────────────────────────
    # S2: 6 bandes (B2, B3, B4, B8, B11, B12)
    b02_pre, b03_pre, b04_pre, b08_pre, b11_pre, _ = s2_pre
    b02_post, b03_post, b04_post, b08_post, b11_post, b12_post = s2_post
    
    # Indices
    ndwi_pre = ndwi(b03_pre, b08_pre)
    ndvi_pre = ndvi(b08_pre, b04_pre)
    bsi_pre = bsi(b11_pre, b04_pre, b08_pre, b02_pre)
    
    ndwi_post = ndwi(b03_post, b08_post)
    mndwi_post = mndwi(b03_post, b11_post)
    ndvi_post = ndvi(b08_post, b04_post)
    bsi_post = bsi(b11_post, b04_post, b08_post, b02_post)
    
    delta_ndwi = ndwi_post - ndwi_pre
    delta_ndvi = ndvi_post - ndvi_pre
    delta_bsi = bsi_post - bsi_pre
    
    # ── Topographie ────────────────────────────────────────────────────
    slope = compute_slope(dem)
    twi = compute_twi(dem)
    flow = np.full_like(dem, 100.0, dtype=np.float32)
    curv = compute_curvature(dem)
    
    # ── Stack final (22 bandes) ──────────────────────────────────────
    stack = np.stack([
        # SAR (5 bandes)
        vv_post,
        vh_post,
        ratio_post,
        delta_vv,
        delta_vh,
        # S2 (6 bandes)
        b02_post,
        b03_post,
        b04_post,
        b08_post,
        b11_post,
        b12_post,
        # Indices (4 bandes)
        ndwi_post,
        mndwi_post,
        ndvi_post,
        bsi_post,
        # Deltas (3 bandes)
        delta_ndwi,
        delta_ndvi,
        delta_bsi,
        # Topographie (4 bandes)
        slope,
        twi,
        flow,
        curv,
    ], axis=0)
    
    return stack


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 70)
    print("📁 PRÉPROCESSING LAND/BOLIVHINE")
    print("=" * 70)
    
    print("\n📁 Chargement des données...")
    
    # ── Chargement des fichiers ──────────────────────────────────────
    # S1 pre
    s1_pre_path = f"{DATA_DIR}/{PREFIX}_s1_pre.tif"
    if os.path.exists(s1_pre_path):
        with rasterio.open(s1_pre_path) as s:
            s1_pre_arr = np.nan_to_num(s.read().astype(np.float32))
        print(f"   S1 pre: {s1_pre_arr.shape}")
    else:
        print(f"   ⚠️ S1 pre non trouvé: {s1_pre_path}")
        # Créer un placeholder
        with rasterio.open(f"{DATA_DIR}/{PREFIX}_s1_post.tif") as s:
            s1_pre_arr = np.zeros_like(s.read().astype(np.float32))
        print(f"   S1 pre: placeholder {s1_pre_arr.shape}")
    
    # S1 post
    with rasterio.open(f"{DATA_DIR}/{PREFIX}_s1_post.tif") as s:
        s1_post_arr = np.nan_to_num(s.read().astype(np.float32))
    print(f"   S1 post: {s1_post_arr.shape}")
    
    # S2 pre
    s2_pre_path = f"{DATA_DIR}/{PREFIX}_s2_pre.tif"
    if os.path.exists(s2_pre_path):
        with rasterio.open(s2_pre_path) as s:
            s2_pre_arr = np.nan_to_num(s.read().astype(np.float32)) / 10000
        print(f"   S2 pre: {s2_pre_arr.shape}")
    else:
        print(f"   ⚠️ S2 pre non trouvé: {s2_pre_path}")
        # Utiliser S2 post comme proxy
        with rasterio.open(f"{DATA_DIR}/{PREFIX}_s2_post.tif") as s:
            s2_pre_arr = np.nan_to_num(s.read().astype(np.float32)) / 10000
        print(f"   S2 pre: proxy {s2_pre_arr.shape}")
    
    # S2 post
    with rasterio.open(f"{DATA_DIR}/{PREFIX}_s2_post.tif") as s:
        s2_post_arr = np.nan_to_num(s.read().astype(np.float32)) / 10000
    print(f"   S2 post: {s2_post_arr.shape}")
    
    # DEM
    with rasterio.open(f"{DATA_DIR}/{PREFIX}_dem.tif") as s:
        dem = np.nan_to_num(s.read(1).astype(np.float32))
    print(f"   DEM: {dem.shape}")
    
    # ── Vérification et redimensionnement ────────────────────────────
    H, W = s1_post_arr.shape[1], s1_post_arr.shape[2]
    print(f"\n📐 Taille cible: {H}×{W}")
    
    if s1_pre_arr.shape[1:] != (H, W):
        s1_pre_arr = resize_to(s1_pre_arr, H, W)
        print(f"   S1 pre redimensionné: {s1_pre_arr.shape}")
    
    if s2_pre_arr.shape[1:] != (H, W):
        s2_pre_arr = resize_to(s2_pre_arr, H, W)
        print(f"   S2 pre redimensionné: {s2_pre_arr.shape}")
    
    if s2_post_arr.shape[1:] != (H, W):
        s2_post_arr = resize_to(s2_post_arr, H, W)
        print(f"   S2 post redimensionné: {s2_post_arr.shape}")
    
    if dem.shape != (H, W):
        dem = resize_to(dem[np.newaxis], H, W)[0]
        print(f"   DEM redimensionné: {dem.shape}")
    
    # ── Construction du stack ─────────────────────────────────────────
    print("\n🔄 Construction du stack 22 bandes...")
    stack = build_stack(s1_pre_arr, s1_post_arr, s2_pre_arr, s2_post_arr, dem)
    print(f"   Stack: {stack.shape}")
    
    # ── Découpage en patches ──────────────────────────────────────────
    print(f"\n📦 Découpage en patches ({PATCH_SIZE}×{PATCH_SIZE})...")
    
    patches, coords = [], []
    for r in range(0, H - PATCH_SIZE + 1, STRIDE):
        for c in range(0, W - PATCH_SIZE + 1, STRIDE):
            patch = stack[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE].copy()
            
            # Normalisation par canal
            norm = np.zeros_like(patch)
            for ch in range(22):
                norm[ch] = normalize(patch[ch], is_delta=(ch in DELTA_CHANNELS))
            
            patches.append(norm)
            coords.append((r, c))
    
    patches = np.array(patches, dtype=np.float32)
    coords = np.array(coords)
    
    print(f"   Patches: {len(patches):,}")
    print(f"   Shape: {patches.shape}")
    print(f"   Coords: {coords.shape}")
    
    # ── Sauvegarde ─────────────────────────────────────────────────────
    print("\n💾 Sauvegarde...")
    
    np.save(f"{OUT_DIR}/land_bolivhine_patches.npy", patches)
    np.save(f"{OUT_DIR}/land_bolivhine_coords.npy", coords)
    
    with open(f"{OUT_DIR}/land_bolivhine_shape.json", "w") as f:
        json.dump({"H": H, "W": W}, f)
    
    print(f"\n✅ {len(patches):,} patches sauvegardés dans {OUT_DIR}/")
    print("   - land_bolivhine_patches.npy")
    print("   - land_bolivhine_coords.npy")
    print("   - land_bolivhine_shape.json")
    print("\n" + "=" * 70)
    print("✅ PRÉPROCESSING TERMINÉ")
    print("=" * 70)


if __name__ == "__main__":
    main()