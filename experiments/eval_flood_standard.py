"""
Protocole standard Sen1Floods11 pour TOUS les tableaux d'inondation : pixels non etiquetes (-1) ignores, seuils ajustes
sous le meme protocole. IoU/F1/precision/rappel pooles sur le split officiel (test : 90 tuiles ; Bolivie : 15 tuiles).
Usage (racine du projet) :  python experiments\eval_flood_standard.py
Sortie : outputs/results/flood_standard_protocol.json (+ affichage)
"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
from skimage.filters import threshold_otsu
from src.data.dataset_flood_full import HAND, SPLITS, build_stack
from src.models.segformer_22ch import build_segformer_22ch

CSV = {"train": "flood_train_data.csv", "test": "flood_test_data.csv", "bolivia": "flood_bolivia_data.csv"}
OPT = list(range(3, 20)); OPT_ORIG = list(range(5, 18))

def stems(split):
    df = pd.read_csv(f"{SPLITS}/{CSV[split]}", header=None)
    return [os.path.basename(str(r[0]).strip()).replace("_S1Hand.tif", "") for r in df.itertuples(index=False)]
def raw_label(st):
    with rasterio.open(f"{HAND}/LabelHand/{st}_LabelHand.tif") as s: return s.read(1)
def s2_indices(st):
    with rasterio.open(f"{HAND}/S2Hand/{st}_S2Hand.tif") as s: b = np.clip(s.read().astype(np.float32) / 10000.0, 0, 1)
    g, nir, sw = b[2], b[7], b[11]
    return dict(NDWI=(g - nir) / (g + nir + 1e-6), MNDWI=(g - sw) / (g + sw + 1e-6))
def sc(c):
    tp, fp, fn = c
    return dict(iou=round(tp / max(tp + fp + fn, 1), 4), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4))
def add(c, pred, raw):
    v = raw != -1; g = raw == 1
    c[0] += int((pred & g & v).sum()); c[1] += int((pred & ~g & v).sum()); c[2] += int((~pred & g & v).sum())
def load_model(p):
    m = build_segformer_22ch().cuda()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
    return m.eval()

res = {}
# ---------- baselines (test, puis Bolivie) : seuils ajustes sur train, pixels -1 ignores
tr_vh, sweep = [], {k: {round(t, 2): [0, 0, 0] for t in np.arange(-0.5, 0.501, 0.05)} for k in ("NDWI", "MNDWI")}
for st in stems("train"):
    raw = raw_label(st); v = raw != -1
    x = build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif")
    tr_vh.append(x[1][v]); ix = s2_indices(st)
    for k in sweep:
        for t, c in sweep[k].items(): add(c, ix[k] > t, raw)
otsu_global = threshold_otsu(np.concatenate(tr_vh)); del tr_vh
best = {k: max(sweep[k], key=lambda t: sc(sweep[k][t])["iou"]) for k in sweep}
print("seuils ajustes sur train (pixels -1 ignores) :", {"Otsu VH": float(otsu_global), **best})
for split in ("test", "bolivia"):
    names = stems(split); stacks = []
    for st in names:
        stacks.append((st, build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif"), raw_label(st)))
    print(f"[{split}] {len(stacks)} tuiles")
    c1, c2 = [0, 0, 0], [0, 0, 0]
    for st, x, raw in stacks:
        v = raw != -1
        add(c1, x[1] < (threshold_otsu(x[1][v]) if v.any() else threshold_otsu(x[1])), raw)
        add(c2, x[1] < otsu_global, raw)
    res[f"{split} | Otsu VH par tuile"] = sc(c1); res[f"{split} | Otsu VH seuil train"] = sc(c2)
    for k in ("NDWI", "MNDWI"):
        for lab, thr in (("> 0", 0.0), (f"seuil train ({best[k]:.2f})", best[k])):
            c = [0, 0, 0]
            for st, x, raw in stacks: add(c, s2_indices(st)[k] > thr, raw)
            res[f"{split} | {k} {lab}"] = sc(c)
    # ---------- modeles
    MODELS = {f"dropout 3-19 s{s}": f"outputs/best_segformer_flood_dropout_fixedmask_s{s}.pt" for s in (0, 1, 2)}
    MODELS.update({f"SAR dedie s{s}": f"outputs/best_segformer_flood_sar_dedicated_s{s}.pt" for s in (0, 1, 2)})
    MODELS["sans dropout"] = "outputs/best_segformer_flood_full.pt"
    MODELS["dropout 5-17 (ancien)"] = "outputs/best_segformer_flood_dropout.pt"
    for name, path in MODELS.items():
        if not os.path.exists(path): print("absent", path); continue
        m = load_model(path)
        for mode, zero in (("entree complete", []), ("canaux 3-19 a zero", OPT), ("canaux 5-17 a zero", OPT_ORIG)):
            c = [0, 0, 0]
            with torch.no_grad():
                for st, x, raw in stacks:
                    t = torch.from_numpy(x)[None].cuda()
                    for ch in zero: t[:, ch] = 0
                    lg = F.interpolate(m(pixel_values=t).logits, size=raw.shape, mode="bilinear", align_corners=False)
                    add(c, lg.argmax(1)[0].cpu().numpy() == 1, raw)
            res[f"{split} | {name} | {mode}"] = sc(c)
        del m; torch.cuda.empty_cache()
# ---------- moyennes sur 3 graines (ecart-type empirique, ddof=1)
for split in ("test", "bolivia"):
    for fam, mode in (("dropout 3-19", "entree complete"), ("dropout 3-19", "canaux 3-19 a zero"), ("SAR dedie", "canaux 3-19 a zero")):
        rows = [res[f"{split} | {fam} s{s} | {mode}"] for s in (0, 1, 2) if f"{split} | {fam} s{s} | {mode}" in res]
        if len(rows) == 3:
            res[f"{split} | {fam} | {mode} | 3 graines"] = {k: dict(mean=round(float(np.mean([r[k] for r in rows])), 4),
                std=round(float(np.std([r[k] for r in rows], ddof=1)), 4)) for k in ("iou", "f1", "precision", "recall")}
for k, v in res.items(): print(f"{k:72s} {v}")
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/flood_standard_protocol.json", "w"), indent=2, ensure_ascii=False)
print("-> outputs/results/flood_standard_protocol.json")
