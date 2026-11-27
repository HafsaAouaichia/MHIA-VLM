"""
Preprocessing birmourad_2021 → patches pour le cas sidi_yahia dans le pipeline.
Lance depuis la racine : python preprocess_birmourad.py
"""
import os, sys, json
import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import zoom

sys.path.insert(0, ".")

DATA_DIR = "data/TEST_DATA"
OUT_DIR  = "data/sidiyahia_patches"
os.makedirs(OUT_DIR, exist_ok=True)

PREFIX = "birmourad_2021"

def safe_read(path, scale=1.0):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32) * scale
    arr[arr < -9990] = np.nan
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

# ── 1. Vérifier bounds ──────────────────────────────────────────────
print("="*55)
print(f"PREPROCESSING {PREFIX} → sidiyahia_patches")
print("="*55)

with rasterio.open(f"{DATA_DIR}/{PREFIX}_s1_pre.tif") as src:
    tr  = Transformer.from_crs(src.crs, 4326, always_xy=True)
    l, b, r, t = src.bounds
    lon1, lat1 = tr.transform(l, b)
    lon2, lat2 = tr.transform(r, t)
    epsg = src.crs.to_epsg()
    H, W = src.height, src.width
    print(f"Bounds: lat {lat1:.4f}-{lat2:.4f} | lon {lon1:.4f}-{lon2:.4f}")
    print(f"Dimensions: {W}×{H} | EPSG:{epsg}")

# ── 2. Lecture ──────────────────────────────────────────────────────
s1_pre  = safe_read(f"{DATA_DIR}/{PREFIX}_s1_pre.tif")
s1_post = safe_read(f"{DATA_DIR}/{PREFIX}_s1_post.tif")
s2_pre  = safe_read(f"{DATA_DIR}/{PREFIX}_s2_pre.tif",  scale=1/10000.0)
s2_post = safe_read(f"{DATA_DIR}/{PREFIX}_s2_post.tif", scale=1/10000.0)
dem_raw = safe_read(f"{DATA_DIR}/{PREFIX}_dem.tif")[0]

H, W = s1_pre.shape[1], s1_pre.shape[2]

# Redimensionner DEM si nécessaire
if dem_raw.shape != (H, W):
    dem = zoom(dem_raw, (H/dem_raw.shape[0], W/dem_raw.shape[1]), order=1).astype(np.float32)
    print(f"DEM redimensionné: {dem_raw.shape} → {dem.shape}")
else:
    dem = dem_raw

# S2 : exactement 6 bandes
if s2_post.shape[0] > 6:
    s2_post = s2_post[:6]
    s2_pre  = s2_pre[:6]

print(f"S1: {s1_pre.shape} | S2: {s2_post.shape} | DEM: {dem.shape}")

# ── 3. Stack + patches ──────────────────────────────────────────────
from src.data.preprocess_algiers import build_stack, normalize, DELTA_CHANNELS

stack = build_stack(s1_pre, s1_post, s2_pre, s2_post, dem)
_, sH, sW = stack.shape
print(f"Stack: {stack.shape}")

PATCH, STRIDE = 128, 64
pc, cc = [], []
for r in range(0, sH - PATCH + 1, STRIDE):
    for c in range(0, sW - PATCH + 1, STRIDE):
        patch = stack[:, r:r+PATCH, c:c+PATCH].copy()
        norm  = np.zeros_like(patch)
        for ch in range(22):
            norm[ch] = normalize(patch[ch], is_delta=(ch in DELTA_CHANNELS))
        norm = np.nan_to_num(norm, nan=0.0, posinf=3.0, neginf=-3.0)
        pc.append(norm)
        cc.append((r, c))

patches = np.array(pc, dtype=np.float32)
coords  = np.array(cc)
print(f"Patches: {patches.shape} ({patches.nbytes/1e6:.1f} MB)")

# ── 4. Sauvegarde ───────────────────────────────────────────────────
np.save(f"{OUT_DIR}/sidiyahia_patches.npy", patches)
np.save(f"{OUT_DIR}/sidiyahia_coords.npy",  coords)
with open(f"{OUT_DIR}/sidiyahia_shape.json", "w") as f:
    json.dump({"H": sH, "W": sW}, f)

print(f"\n✅ Sauvegardé dans {OUT_DIR}/")
print(f"\nCASE_CONFIG['sidi_yahia'] à utiliser :")
print(f"  geo_ref  : data/TEST_DATA/{PREFIX}_s2_post.tif")
print(f"  dem_path : data/TEST_DATA/{PREFIX}_dem.tif")
print(f"  lat_min={lat1:.4f}, lat_max={lat2:.4f}")
print(f"  lon_min={lon1:.4f}, lon_max={lon2:.4f}")
