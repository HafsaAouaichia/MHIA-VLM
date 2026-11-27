import sys, os, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from skimage.filters import threshold_otsu
from src.data.dataset_flood_full import HAND, SPLITS, build_stack, load_label
from src.models.segformer_22ch import build_segformer_22ch

MODELS = {
    "dropout (3-19), deployed": ("outputs/best_segformer_flood_dropout_fixedmask_s0.pt", False),
    "SAR-only dedicated": ("outputs/best_segformer_flood_sar_dedicated_s0.pt", False),
    "no dropout": ("outputs/best_segformer_flood_full.pt", False),
    "earlier dropout (5-17)": ("outputs/best_segformer_flood_dropout.pt", False),
}
OPT = list(range(3, 20))
CSV = {"test": "flood_test_data.csv", "bolivia": "flood_bolivia_data.csv"}

def stems(split):
    df = pd.read_csv(f"{SPLITS}/{CSV[split]}", header=None)
    return [os.path.basename(str(r[0]).strip()).replace("_S1Hand.tif", "") for r in df.itertuples(index=False)]

def raw_label(stem):
    with rasterio.open(f"{HAND}/LabelHand/{stem}_LabelHand.tif") as s:
        return s.read(1)

def load_model(path):
    m = build_segformer_22ch().cuda()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
    return m.eval()

def acc(tp, fp, fn):
    iou = tp / max(tp + fp + fn, 1); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(iou=round(iou, 4), f1=round(f1, 4), precision=round(p, 4), recall=round(r, 4))

def counts(pred, raw, tot_all, tot_valid):
    g = raw == 1
    tot_all[0] += int((pred & g).sum()); tot_all[1] += int((pred & ~g).sum()); tot_all[2] += int((~pred & g).sum())
    v = raw != -1
    tot_valid[0] += int((pred & g & v).sum()); tot_valid[1] += int((pred & ~g & v).sum()); tot_valid[2] += int((~pred & g & v).sum())

results = {}
for split in ["test", "bolivia"]:
    names = stems(split)
    stacks = []
    for st in names:
        x = build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif")
        stacks.append((st, x, raw_label(st)))
    print(f"[{split}] {len(stacks)} tuiles")
    otsu_all, otsu_valid = [0, 0, 0], [0, 0, 0]
    for st, x, raw in stacks:
        vh = x[1]; valid = raw != -1
        thr = threshold_otsu(vh[valid]) if valid.any() else threshold_otsu(vh)
        counts(vh < thr, raw, otsu_all, otsu_valid)
    results[f"{split} | Otsu VH"] = {"minus1_as_background": acc(*otsu_all), "minus1_ignored": acc(*otsu_valid)}
    for name, (path, _) in MODELS.items():
        if not os.path.exists(path):
            print("absent:", path); continue
        model = load_model(path)
        for mode, zero in (("full", []), ("optical 3-19 zeroed", OPT)):
            a, v = [0, 0, 0], [0, 0, 0]
            with torch.no_grad():
                for st, x, raw in stacks:
                    t = torch.from_numpy(x)[None].cuda()
                    for c in zero: t[:, c] = 0
                    lg = F.interpolate(model(pixel_values=t).logits, size=raw.shape, mode="bilinear", align_corners=False)
                    counts(lg.argmax(1)[0].cpu().numpy() == 1, raw, a, v)
            results[f"{split} | {name} | {mode}"] = {"minus1_as_background": acc(*a), "minus1_ignored": acc(*v)}
        del model; torch.cuda.empty_cache()
for k, v in results.items():
    print(f"{k:70s} bg: IoU {v['minus1_as_background']['iou']:.3f} F1 {v['minus1_as_background']['f1']:.3f} | ignore: IoU {v['minus1_ignored']['iou']:.3f} F1 {v['minus1_ignored']['f1']:.3f}")
os.makedirs("outputs", exist_ok=True)
json.dump(results, open("outputs/eval_bolivia.json", "w"), indent=2)
