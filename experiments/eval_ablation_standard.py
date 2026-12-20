"""
Ablations par groupes de canaux sous le protocole standard (pixels -1 ignores), test officiel (90 tuiles).
 - modele sans dropout (best_segformer_flood_full.pt) : groupes de canaux mis a zero (ancien Tableau 5)
 - ancien checkpoint dropout 5-17 (best_segformer_flood_dropout.pt) : jeux de canaux a zero (ancien eval_flood_masking)
Usage (racine du projet) :  python experiments/eval_ablation_standard.py
Sortie : outputs/results/ablation_standard_protocol.json
"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
from src.data.dataset_flood_full import HAND, SPLITS, build_stack
from src.models.segformer_22ch import build_segformer_22ch

def stems(split):
    df = pd.read_csv(f"{SPLITS}/flood_{split}_data.csv", header=None)
    return [os.path.basename(str(r[0]).strip()).replace("_S1Hand.tif", "") for r in df.itertuples(index=False)]
def raw_label(st):
    with rasterio.open(f"{HAND}/LabelHand/{st}_LabelHand.tif") as s: return s.read(1)
def load_model(p):
    m = build_segformer_22ch().cuda()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
    return m.eval()

tiles = [(st, build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif"), raw_label(st)) for st in stems("test")]
print(len(tiles), "tuiles")
JOBS = {
  "outputs/best_segformer_flood_full.pt": {
    "aucun (modele complet)": [], "SAR (0-2)": [0, 1, 2], "bandes optiques (3-15)": list(range(3, 16)),
    "indices spectraux (16-19)": [16, 17, 18, 19], "NDWI + MNDWI (17-18)": [17, 18],
    "MNDWI + EVI (18-19)": [18, 19], "canaux vides (20-21)": [20, 21]},
  "outputs/best_segformer_flood_dropout.pt": {
    "aucun masque": [], "canaux 5-17": list(range(5, 18)), "canaux 3-19": list(range(3, 20)),
    "canaux 5-19": list(range(5, 20)), "canaux 3-4 (B1, B2)": [3, 4], "canaux 18-19 (MNDWI, EVI)": [18, 19]},
}
res = {}
for path, sets in JOBS.items():
    m = load_model(path)
    for name, zero in sets.items():
        tp = fp = fn = 0
        with torch.no_grad():
            for st, x, raw in tiles:
                t = torch.from_numpy(x)[None].cuda()
                for c in zero: t[:, c] = 0
                lg = F.interpolate(m(pixel_values=t).logits, size=raw.shape, mode="bilinear", align_corners=False)
                p = lg.argmax(1)[0].cpu().numpy() == 1; g = raw == 1; v = raw != -1
                tp += int((p & g & v).sum()); fp += int((p & ~g & v).sum()); fn += int((~p & g & v).sum())
        r = dict(iou=round(tp / max(tp + fp + fn, 1), 4), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                 precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4), tp=tp, fp=fp, fn=fn)
        res[f"{os.path.basename(path)} | {name}"] = r
        print(f"{os.path.basename(path):42s} {name:30s} IoU {r['iou']:.4f} F1 {r['f1']:.4f}")
    del m; torch.cuda.empty_cache()
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/ablation_standard_protocol.json", "w"), indent=2, ensure_ascii=False)
print("-> outputs/results/ablation_standard_protocol.json")
