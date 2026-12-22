"""
Experience a un facteur a la fois pour expliquer l'ecart SAR seul 0.609 (ancien) / 0.553 (actuel).
Base = experiments/train_flood_sar_dedicated.py. Evaluation val/test au protocole standard (pixels -1 ignores).
Usage (racine du projet) :
  python experiments\train_flood_sar_factor.py --tag base   --seed 0
  python experiments\train_flood_sar_factor.py --tag lr10   --seed 0 --lr_enc 6e-5 --lr_head 6e-4
  python experiments\train_flood_sar_factor.py --tag vv_vh  --seed 0 --two_channels
  python experiments\train_flood_sar_factor.py --tag neg1bg --seed 0 --neg1_background
Sortie : outputs/results/results_flood_sar_factor_<tag>_s<seed>.json et outputs/best_segformer_flood_sar_factor_<tag>_s<seed>.pt
"""
import sys, json, os, time, argparse
sys.path.insert(0, ".")
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--lr_enc", type=float, default=6e-6); ap.add_argument("--lr_head", type=float, default=6e-5)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
ap.add_argument("--two_channels", action="store_true", help="VV et VH seuls : canal 2 (VV-VH) mis a zero")
ap.add_argument("--neg1_background", action="store_true", help="entrainement : pixels -1 comptes comme fond (ancien protocole)")
a = ap.parse_args()
SEED, EPOCHS, PATIENCE, BATCH = a.seed, a.epochs, a.patience, 4
OPT = list(range(3, 20)); ZERO = OPT + ([2] if a.two_channels else [])
torch.manual_seed(SEED); np.random.seed(SEED)

def zero_in(x):
    x = x.clone(); x[:, ZERO] = 0.0
    return x

def loss_fn(logits, y):
    if a.neg1_background:
        y = y.clone(); y[y == -1] = 0
    valid = ((y == 0) | (y == 1))
    yv = y.clone(); yv[~valid] = 0
    ce_focal = F.cross_entropy(logits, yv, reduction="none")
    pt = torch.exp(-ce_focal)
    focal = (((1 - pt) ** 2) * ce_focal)[valid].mean()
    prob = logits.softmax(1)[:, 1] * valid
    tgt = (yv == 1).float() * valid
    dice = 1 - (2 * (prob * tgt).sum() + 1) / (prob.sum() + tgt.sum() + 1)
    return 0.5 * dice + 0.5 * focal

def evaluate(model, loader):
    tp = fp = fn = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = zero_in(x).cuda(), y.cuda()
            lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            p = lg.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    iou = tp / (tp + fp + fn + 1e-9); f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    return dict(iou=round(iou, 4), f1=round(f1, 4), precision=round(tp / (tp + fp + 1e-9), 4), recall=round(tp / (tp + fn + 1e-9), 4))

train = DataLoader(Sen1Floods11FullDataset("train"), batch_size=BATCH, shuffle=True, num_workers=0)
val = DataLoader(Sen1Floods11FullDataset("val"), batch_size=BATCH, shuffle=False, num_workers=0)
test = DataLoader(Sen1Floods11FullDataset("test"), batch_size=BATCH, shuffle=False, num_workers=0)
model = build_segformer_22ch().cuda()
head = [p for n, p in model.named_parameters() if "decode_head" in n]
enc = [p for n, p in model.named_parameters() if "decode_head" not in n]
opt = torch.optim.AdamW([{"params": enc, "lr": a.lr_enc}, {"params": head, "lr": a.lr_head}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")
best, bad, best_ep = -1, 0, 0
os.makedirs("outputs/results", exist_ok=True)
name = f"{a.tag}_s{SEED}"
ck = f"outputs/best_segformer_flood_sar_factor_{name}.pt"
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0; t0 = time.time()
    for x, y in train:
        x, y = zero_in(x).cuda(), y.cuda()
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss_fn(lg.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item()
    sched.step()
    v = evaluate(model, val)
    flag = ""
    if v["iou"] > best:
        best, bad, best_ep = v["iou"], 0, ep
        torch.save({"model_state_dict": model.state_dict()}, ck); flag = "*** BEST"
    else:
        bad += 1
    print(f"[{name}] ep {ep:2d} | loss {tl/len(train):.4f} | val SAR-only IoU {v['iou']:.4f} | {time.time()-t0:.0f}s {flag}")
    if bad >= PATIENCE:
        print("early stopping"); break
model.load_state_dict(torch.load(ck, weights_only=False)["model_state_dict"])
out = {"tag": a.tag, "seed": SEED, "args": vars(a), "best_epoch": best_ep, "best_val_iou": round(best, 4), "test_sar_only": evaluate(model, test)}
print(json.dumps(out, indent=2))
json.dump(out, open(f"outputs/results/results_flood_sar_factor_{name}.json", "w"), indent=2)
