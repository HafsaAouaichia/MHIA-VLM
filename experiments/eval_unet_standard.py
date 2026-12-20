"""U-Net inondation (base 32, graine 0) sous le protocole standard (pixels -1 ignores) : test officiel et Bolivie.
Usage (racine du projet) :  python experiments/eval_unet_standard.py"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, rasterio, torch
import torch.nn.functional as F
from src.data.dataset_flood_full import HAND, SPLITS, build_stack
from src.models.mhia_unet import UNet

CK = "outputs/best_unet_flood_b32_s0.pt"
m = UNet(22, 2, 32).cuda()
ck = torch.load(CK, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
print(m.load_state_dict(sd)); m.eval()
def stems(split):
    df = pd.read_csv(f"{SPLITS}/flood_{split}_data.csv", header=None)
    return [os.path.basename(str(r[0]).strip()).replace("_S1Hand.tif", "") for r in df.itertuples(index=False)]
def raw_label(st):
    with rasterio.open(f"{HAND}/LabelHand/{st}_LabelHand.tif") as s: return s.read(1)
res = {}
for split in ("test", "bolivia"):
    tiles = [(build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif"), raw_label(st)) for st in stems(split)]
    for mode, zero in (("entree complete", []), ("canaux 3-19 a zero", list(range(3, 20)))):
        tp = fp = fn = 0
        with torch.no_grad():
            for x, raw in tiles:
                t = torch.from_numpy(x)[None].cuda()
                for c in zero: t[:, c] = 0
                out = m(t); out = out.logits if hasattr(out, "logits") else out
                out = F.interpolate(out, size=raw.shape, mode="bilinear", align_corners=False) if out.shape[-2:] != raw.shape else out
                p = out.argmax(1)[0].cpu().numpy() == 1; g = raw == 1; v = raw != -1
                tp += int((p & g & v).sum()); fp += int((p & ~g & v).sum()); fn += int((~p & g & v).sum())
        r = dict(iou=round(tp / max(tp + fp + fn, 1), 4), f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4),
                 precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4))
        res[f"{split} | U-Net | {mode}"] = r; print(split, mode, r)
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/unet_standard_protocol.json", "w"), indent=2)
