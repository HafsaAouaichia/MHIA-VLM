import sys, json, os
sys.path.insert(0, ".")
import numpy as np
import torch
from torch.utils.data import DataLoader
from skimage.filters import threshold_otsu
from src.data.dataset_flood_full import Sen1Floods11FullDataset

VH = 1

def collect(split):
    out = []
    for x, y in DataLoader(Sen1Floods11FullDataset(split), batch_size=1, shuffle=False, num_workers=0):
        out.append((x[0, VH].numpy().astype(np.float64), y[0].numpy()))
    return out

def score(tp, fp, fn):
    iou = tp / max(tp + fp + fn, 1)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(iou=round(iou, 4), f1=round(f1, 4), precision=round(p, 4), recall=round(r, 4))

def run(tiles, thr_fn):
    tp = fp = fn = 0
    for vh, y in tiles:
        valid = (y == 0) | (y == 1)
        pred = vh < thr_fn(vh, valid)
        g = y == 1
        tp += int((pred & g & valid).sum()); fp += int((pred & ~g & valid).sum()); fn += int((~pred & g & valid).sum())
    return score(tp, fp, fn)

train, test = collect("train"), collect("test")
all_train = np.concatenate([vh[(y == 0) | (y == 1)] for vh, y in train])
thr_train = threshold_otsu(all_train)
res = {
    "otsu_per_tile": run(test, lambda vh, v: threshold_otsu(vh[v])),
    "otsu_global_threshold_fitted_on_train": run(test, lambda vh, v: thr_train),
}
for k, v in res.items():
    print(f"{k:45s} {v}")
os.makedirs("outputs", exist_ok=True)
json.dump(res, open("outputs/otsu_baseline.json", "w"), indent=2)
