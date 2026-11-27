# Script à lancer depuis la racine du projet
# 1. Vérifie les bounds des nouveaux fichiers Sidi Yahia
# 2. Génère les patches
# Lance : python check_and_preprocess.py

import os, sys, json
import numpy as np
import rasterio
from pyproj import Transformer

sys.path.insert(0, ".")

DATA_DIR = "data/SIDIYAHIA"
OUT_DIR  = "data/sidiyahia_patches"
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Vérifier les bounds ──────────────────────────────────────────
print("="*55)
print("1. VÉRIFICATION BOUNDS")
print("="*55)
with rasterio.open(f"{DATA_DIR}/sidi_yahia_2017_v2_s1_pre.tif") as src:
    tr = Transformer.from_crs(src.crs, 4326, always_xy=True)
    l, b, r, t = src.bounds
    lon1, lat1 = tr.transform(l, b)
    lon2, lat2 = tr.transform(r, t)
    epsg = src.crs.to_epsg()
    H_s1, W_s1 = src.height, src.width
    print(f"S1: {W_s1}×{H_s1} | EPSG:{epsg}")
    print(f"Bounds: lat {lat1:.4f}-{lat2:.4f} | lon {lon1:.4f}-{lon2:.4f}")

with rasterio.open(f"{DATA_DIR}/sidi_yahia_2017_v2_s2_post.tif") as src:
    H_s2, W_s2 = src.height, src.width
    print(f"S2: {W_s2}×{H_s2}")

print(f"\nZone attendue (Bir Mourad Raïs) : lat≈36.7-36.9, lon≈2.9-3.3")
ok = (2.8 < lon1 < 3.4 and 36.5 < lat1 < 37.0)
print(f"Zone correcte : {'✅ OUI' if ok else '❌ NON — mauvais fichier encore'}")

if not ok:
    print("STOP — les fichiers ne couvrent pas la bonne zone.")
    sys.exit(1)

# ── 2. Preprocessing ───────────────────────────────────────────────
print("\n" + "="*55)
print("2. PREPROCESSING → patches 128×128, 22 canaux")
print("="*55)

from src.data.preprocess_algiers import build_stack, normalize, DELTA_CHANNELS

EPS = 1e-6

def safe_read(path, scale=1.0):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32) * scale
    arr[arr < -9990] = np.nan
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

print("Lecture S1 pre/post...")
s1_pre  = safe_read(f"{DATA_DIR}/sidi_yahia_2017_v2_s1_pre.tif")
s1_post = safe_read(f"{DATA_DIR}/sidi_yahia_2017_v2_s1_post.tif")

print("Lecture S2 pre/post...")
s2_pre  = safe_read(f"{DATA_DIR}/sidi_yahia_2017_v2_s2_pre.tif",  scale=1/10000.0)
s2_post = safe_read(f"{DATA_DIR}/sidi_yahia_2017_v2_s2_post.tif", scale=1/10000.0)

print("Lecture DEM...")
dem = safe_read(f"{DATA_DIR}/sidi_yahia_2017_v2_dem.tif")[0]

# Redimensionner DEM si nécessaire
H, W = s1_pre.shape[1], s1_pre.shape[2]
if dem.shape != (H, W):
    from scipy.ndimage import zoom
    dem = zoom(dem, (H/dem.shape[0], W/dem.shape[1]), order=1).astype(np.float32)
    print(f"DEM redimensionné → {dem.shape}")

# S2 : prendre 6 bandes si plus
if s2_post.shape[0] > 6:
    s2_post = s2_post[:6]
    s2_pre  = s2_pre[:6]

print(f"\nShapes: S1={s1_pre.shape} S2={s2_post.shape} DEM={dem.shape}")

print("Construction stack 22ch...")
stack = build_stack(s1_pre, s1_post, s2_pre, s2_post, dem)
_, sH, sW = stack.shape
print(f"Stack: {stack.shape}")

# Patches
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

np.save(f"{OUT_DIR}/sidiyahia_patches.npy", patches)
np.save(f"{OUT_DIR}/sidiyahia_coords.npy",  coords)
with open(f"{OUT_DIR}/sidiyahia_shape.json", "w") as f:
    json.dump({"H": sH, "W": sW}, f)

print(f"\n✅ Sauvegardé dans {OUT_DIR}/")
print(f"   CASE_CONFIG bbox → lat {lat1:.3f}-{lat2:.3f} | lon {lon1:.3f}-{lon2:.3f}")
print(f"\n   À mettre dans CASE_CONFIG['sidi_yahia'] :")
print(f"   lat_min={lat1:.3f}, lat_max={lat2:.3f}, lon_min={lon1:.3f}, lon_max={lon2:.3f}")
