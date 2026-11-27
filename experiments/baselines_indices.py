"""Seuils MNDWI / NDWI sur Sen1Floods11 (test officiel, 90 tuiles). IoU poolee, pixels etiquetes -1 exclus.
Methodes : seuil fixe 0 ; Otsu par tuile ; seuil global ajuste sur train (balayage -0.5..0.5, max IoU).
Lancer depuis la racine :  python baselines_indices.py"""
import sys, json, os
sys.path.insert(0, ".")
import numpy as np
from skimage.filters import threshold_otsu
from src.data.dataset_flood_full import Sen1Floods11FullDataset, read_tif

def load(split):
    ds = Sen1Floods11FullDataset(split); out = []
    for s1, s2, lb in ds.samples:
        if s2 is None: continue
        b = read_tif(s2).astype(np.float32) / 10000.0; b = np.clip(b, 0, 1)
        g, nir, sw = b[2], b[7], b[11]
        ndwi = (g - nir) / (g + nir + 1e-6); mndwi = (g - sw) / (g + sw + 1e-6)
        y = read_tif(lb, band1=True).astype(np.int64)
        out.append((dict(NDWI=ndwi, MNDWI=mndwi), y))
    print(split, len(out), "tuiles avec S2"); return out

def counts(tiles, idx, thr_fn, bg=False):
    tp = fp = fn = 0
    for d, y in tiles:
        v = y != -1
        if v.sum() == 0 and not bg: continue
        x = d[idx]; p = x > thr_fn(x, v); g = y == 1
        if bg: v = np.ones_like(v)          # protocole du tableau principal : pixels -1 comptes comme fond
        tp += int((p & g & v).sum()); fp += int((p & ~g & v).sum()); fn += int((~p & g & v).sum())
    return tp, fp, fn

def sc(tp, fp, fn):
    return dict(iou=round(tp / max(tp + fp + fn, 1), 4), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4))

train, test = load("train"), load("test")
res = {}
for idx in ("MNDWI", "NDWI"):
    best = max(np.arange(-0.5, 0.51, 0.05), key=lambda t: sc(*counts(train, idx, lambda x, v, t=t: t))["iou"])
    for proto, bg in (("fond", True), ("ignores", False)):
        res[f"{idx} > 0 [{proto}]"] = sc(*counts(test, idx, lambda x, v: 0.0, bg))
        res[f"{idx} seuil global train ({best:.2f}) [{proto}]"] = sc(*counts(test, idx, lambda x, v, t=best: t, bg))
for k, v in res.items(): print(f"{k:46s} {v}")
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/baselines_indices.json", "w"), indent=2)