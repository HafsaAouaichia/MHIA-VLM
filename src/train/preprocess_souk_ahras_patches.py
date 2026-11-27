# preprocess_souk_ahras_patches.py
"""
Génère les patches pré-calculés pour Souk Ahras, au même format que Jijel :
data/soukahras_patches/soukahras_patches.npy
data/soukahras_patches/soukahras_coords.npy
data/soukahras_patches/soukahras_shape.json
"""
import sys
sys.path.insert(0, '.')

import os
import json
import numpy as np
import rasterio
from scipy.ndimage import zoom

DATA_DIR = "data/soukahras"
OUT_DIR  = "data/sidi_yahia_2017__patches"
PATCH_SIZE = 128
STRIDE = 64
DELTA_CHANNELS = [3, 4, 15, 16, 17]


def resize_to(arr, target_h, target_w):
    _, h, w = arr.shape
    if h == target_h and w == target_w:
        return arr
    zh, zw = target_h / h, target_w / w
    return zoom(arr, (1, zh, zw), order=1).astype(np.float32)


def normalize(arr, is_delta=False):
    arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
    if is_delta:
        sigma = arr.std()
        return np.clip(arr / sigma, -5, 5).astype(np.float32) if sigma > 1e-6 else np.zeros_like(arr, dtype=np.float32)
    mu, sigma = arr.mean(), arr.std()
    return np.clip((arr - mu) / sigma, -5, 5).astype(np.float32) if sigma > 1e-6 else np.zeros_like(arr, dtype=np.float32)


def build_stack(s1_pre, s1_post, s2_pre, s2_post, dem):
    eps = 1e-6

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

    vv_pre, vh_pre = s1_pre[0], s1_pre[1]
    vv_post, vh_post = s1_post[0], s1_post[1]
    ratio_post = vv_post - vh_post
    delta_vv = vv_post - vv_pre
    delta_vh = vh_post - vh_pre

    b02_pre, b03_pre, b04_pre, b08_pre, b11_pre, _ = s2_pre
    b02_post, b03_post, b04_post, b08_post, b11_post, b12_post = s2_post

    ndwi_pre, ndwi_post = ndwi(b03_pre, b08_pre), ndwi(b03_post, b08_post)
    mndwi_post = mndwi(b03_post, b11_post)
    ndvi_pre, ndvi_post = ndvi(b08_pre, b04_pre), ndvi(b08_post, b04_post)
    bsi_pre, bsi_post = bsi(b11_pre, b04_pre, b08_pre, b02_pre), bsi(b11_post, b04_post, b08_post, b02_post)

    delta_ndwi = ndwi_post - ndwi_pre
    delta_ndvi = ndvi_post - ndvi_pre
    delta_bsi  = bsi_post - bsi_pre

    slope = compute_slope(dem)
    twi   = compute_twi(dem)
    flow  = np.full_like(dem, 100.0, dtype=np.float32)
    curv  = compute_curvature(dem)

    return np.stack([
        vv_post, vh_post, ratio_post, delta_vv, delta_vh,
        b02_post, b03_post, b04_post, b08_post, b11_post, b12_post,
        ndwi_post, mndwi_post, ndvi_post, bsi_post,
        delta_ndwi, delta_ndvi, delta_bsi,
        slope, twi, flow, curv,
    ], axis=0)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("📁 Chargement des données Souk Ahras...")

    with rasterio.open(f"{DATA_DIR}/soukahras_s1_pre.tif") as s:
        s1_pre_arr = np.nan_to_num(s.read().astype(np.float32))
    with rasterio.open(f"{DATA_DIR}/soukahras_s1_post.tif") as s:
        s1_post_arr = np.nan_to_num(s.read().astype(np.float32))
    with rasterio.open(f"{DATA_DIR}/soukahras_s2_post.tif") as s:
        s2_post_arr = np.nan_to_num(s.read().astype(np.float32)) / 10000
    with rasterio.open(f"{DATA_DIR}/soukahras_s2_pre.tif") as s:
        s2_pre_arr = np.nan_to_num(s.read().astype(np.float32)) / 10000
    with rasterio.open(f"{DATA_DIR}/soukahras_dem.tif") as s:
        dem = np.nan_to_num(s.read(1).astype(np.float32))

    H, W = s1_pre_arr.shape[1], s1_pre_arr.shape[2]
    print(f"  Taille cible: {H}×{W}")

    if s1_post_arr.shape[1:] != (H, W): s1_post_arr = resize_to(s1_post_arr, H, W)
    if s2_pre_arr.shape[1:]  != (H, W): s2_pre_arr  = resize_to(s2_pre_arr, H, W)
    if s2_post_arr.shape[1:] != (H, W): s2_post_arr = resize_to(s2_post_arr, H, W)
    if dem.shape != (H, W): dem = resize_to(dem[np.newaxis], H, W)[0]

    stack = build_stack(s1_pre_arr, s1_post_arr, s2_pre_arr, s2_post_arr, dem)
    print(f"  Stack: {stack.shape}")

    patches, coords = [], []
    for r in range(0, H - PATCH_SIZE + 1, STRIDE):
        for c in range(0, W - PATCH_SIZE + 1, STRIDE):
            patch = stack[:, r:r+PATCH_SIZE, c:c+PATCH_SIZE].copy()
            norm = np.zeros_like(patch)
            for ch in range(22):
                norm[ch] = normalize(patch[ch], is_delta=(ch in DELTA_CHANNELS))
            patches.append(norm)
            coords.append((r, c))

    patches = np.array(patches, dtype=np.float32)
    coords  = np.array(coords)

    np.save(f"{OUT_DIR}/soukahras_patches.npy", patches)
    np.save(f"{OUT_DIR}/soukahras_coords.npy", coords)
    with open(f"{OUT_DIR}/soukahras_shape.json", "w") as f:
        json.dump({"H": H, "W": W}, f)

    print(f"✅ {len(patches):,} patches sauvegardés dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
