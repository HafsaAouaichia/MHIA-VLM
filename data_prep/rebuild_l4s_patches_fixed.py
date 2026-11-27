import json
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm

L4S_ROOT = Path("data/landslide4sense")
OUT_DIR = Path("data/l4s_patches")
EPS = 1e-6
OFFICIAL_CHANNELS = ["VV","VH","VV/VH_ratio","dVV","dVH","B2","B3","B4","B8","B11","B12","NDWI","MNDWI","NDVI","BSI","dNDWI","dNDVI","dBSI","Slope","TWI","Flow_Acc","Curvature"]
SRC = {"B2": 1, "B3": 2, "B4": 3, "B8": 7, "B11": 10, "B12": 11, "slope": 12}

def to_stack(img):
    b2, b3, b4, b8, b11, b12 = (img[:, :, SRC[k]] for k in ("B2", "B3", "B4", "B8", "B11", "B12"))
    slope = img[:, :, SRC["slope"]]
    ndwi = (b3 - b8) / (b3 + b8 + EPS)
    mndwi = (b3 - b11) / (b3 + b11 + EPS)
    ndvi = (b8 - b4) / (b8 + b4 + EPS)
    bsi = ((b4 + b11) - (b8 + b2)) / ((b4 + b11) + (b8 + b2) + EPS)
    tanb = np.tan(np.deg2rad(np.clip(slope, 0.1, 89.9))) + EPS
    twi = np.log(100.0 / tanb)
    z = np.zeros_like(b2)
    st = np.stack([z, z, z, z, z, b2, b3, b4, b8, b11, b12, ndwi, mndwi, ndvi, bsi, z, z, z, slope, twi, z, z], 0).astype(np.float32)
    return st

def normalize(p):
    out = p.copy()
    for c in range(p.shape[0]):
        sig = out[c].std()
        if sig > 1e-6:
            out[c] = np.clip((out[c] - out[c].mean()) / sig, -5, 5)
    return np.nan_to_num(out, nan=0.0, posinf=3.0, neginf=-3.0)

def mask_of(path):
    with h5py.File(path, "r") as f:
        key = "mask" if "mask" in f else list(f.keys())[0]
        m = f[key][:]
    if m.ndim == 3:
        m = m[:, :, 0]
    return (m > 0).astype(np.uint8)

P, M, skipped = [], [], []
for split in ["train", "validation", "test"]:
    img_dir, mask_dir = L4S_ROOT / "images" / split, L4S_ROOT / "annotations" / split
    if not img_dir.exists():
        continue
    names = {f.stem for f in mask_dir.glob("*.h5")}
    for ip in tqdm(sorted(img_dir.glob("*.h5")), desc=split):
        stem = ip.stem
        num = stem.replace("image_", "")
        cand = [stem, f"mask_{num}", f"label_{num}"]
        mp = next((mask_dir / f"{c}.h5" for c in cand if c in names), None)
        if mp is None:
            continue
        try:
            with h5py.File(ip, "r") as f:
                img = f["img"][:].astype(np.float32)
            m = mask_of(mp)
            p = normalize(to_stack(img))
        except Exception as e:
            skipped.append((split, ip.name, mp.name, repr(e)))
            continue
        P.append(p)
        M.append(m)
print("ignores:", len(skipped))
for k in skipped:
    print("  ", k)
P = np.array(P, dtype=np.float32); M = np.array(M, dtype=np.uint8)
print("patches", P.shape, "masks", M.shape)
np.save(OUT_DIR / "l4s_patches_v3.npy", P); np.save(OUT_DIR / "l4s_masks_v3.npy", M)
json.dump({"n_patches": int(len(P)), "channel_order": OFFICIAL_CHANNELS, "source_bands": SRC}, open(OUT_DIR / "l4s_stats_v3.json", "w"), indent=2)