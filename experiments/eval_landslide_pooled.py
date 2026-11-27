import sys, json
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from src.models.segformer_22ch import build_segformer_22ch

TAG = sys.argv[1] if len(sys.argv) > 1 else "v2"
CKPT = sys.argv[2] if len(sys.argv) > 2 else "outputs/best_segformer_landslide_v2_adainit.pt"
X = np.load(f"data/l4s_patches/l4s_patches_{TAG}.npy", mmap_mode="r")
Y = np.load(f"data/l4s_patches/l4s_masks_{TAG}.npy", mmap_mode="r")
np.random.seed(42)
n = len(X); idx = np.random.permutation(n)
test_idx = idx[int(0.70 * n) + int(0.15 * n):]
print("test patches:", len(test_idx))
m = build_segformer_22ch().cuda()
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck); m.eval()
res = {}
bins = np.linspace(0, 1, 16)
conf_sum = np.zeros(15); acc_sum = np.zeros(15); cnt = np.zeros(15)
for zero_name, zero in (("full", []), ("optical 5-17 zeroed", list(range(5, 18)))):
    for thr in (0.5, 0.35):
        tp = fp = fn = 0
        with torch.no_grad():
            for i in range(0, len(test_idx), 16):
                ii = np.sort(test_idx[i:i + 16])
                x = torch.from_numpy(X[ii].copy()).float().cuda(); y = torch.from_numpy(Y[ii].copy()).long().cuda()
                for c in zero: x[:, c] = 0
                pr = F.interpolate(m(pixel_values=x).logits, size=(128, 128), mode="bilinear", align_corners=False).softmax(1)[:, 1]
                if not zero and thr == 0.5:
                    b = np.clip(np.digitize(pr.cpu().numpy().ravel(), bins) - 1, 0, 14); yy = (y == 1).cpu().numpy().ravel()
                    np.add.at(cnt, b, 1); np.add.at(conf_sum, b, pr.cpu().numpy().ravel()); np.add.at(acc_sum, b, yy)
                p = pr > thr
                tp += int((p & (y == 1)).sum()); fp += int((p & (y == 0)).sum()); fn += int((~p & (y == 1)).sum())
        iou = tp / (tp + fp + fn + 1e-9); f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        res[f"{zero_name}, thr {thr}"] = dict(iou=round(iou, 4), f1=round(f1, 4), precision=round(tp / (tp + fp + 1e-9), 4), recall=round(tp / (tp + fn + 1e-9), 4))
        print(f"{zero_name:22s} thr {thr}: {res[f'{zero_name}, thr {thr}']}")
ece = float((cnt / cnt.sum() * np.abs(acc_sum / np.maximum(cnt, 1) - conf_sum / np.maximum(cnt, 1))).sum())
print("ECE (pixels, 15 bins, full input):", round(ece, 4))
res["ece_pixels_15bins"] = round(ece, 4)
json.dump(res, open(f"outputs/eval_landslide_pooled_{TAG}.json", "w"), indent=2)