"""
RÃ©entraÃ®nement du flood avec modality dropout sur TOUS les canaux dÃ©rivÃ©s de l'optique (3-19),
donc un vrai mode Â« SAR seul Â» (VV, VH, VV-VH) Ã  l'infÃ©rence.

Identique Ã  src/train/train_flood_with_dropout.py, sauf :
  - optical_channels = canaux 3 Ã  19 (13 bandes S2 + NDVI, NDWI, MNDWI, EVI)
  - graine passÃ©e en argument ; sorties sous d'autres noms (rien n'est Ã©crasÃ©)

Lancer depuis la racine :   python scripts/train_flood_dropout_lr10.py 0
DurÃ©e : environ 85 minutes par graine sur une RTX 3060 portable.
"""
import sys, os, json, time, random
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch, DiceFocalLoss

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
TAG = f"lr10_s{SEED}"
CFG = {"batch_size": 4, "epochs": 60, "lr_backbone": 6e-5, "lr_head": 6e-4, "weight_decay": 0.01, "patience": 12,
       "mixed_precision": True, "modality_dropout_p": 0.30, "optical_channels": list(range(3, 20)), "seed": SEED}

train_ds = Sen1Floods11FullDataset("train"); val_ds = Sen1Floods11FullDataset("val"); test_ds = Sen1Floods11FullDataset("test")
train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)

model = build_segformer_22ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
optimizer = AdamW([{"params": list(model.segformer.parameters()), "lr": CFG["lr_backbone"]},
                   {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"]}], weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)
scaler = GradScaler(enabled=CFG["mixed_precision"])
opt_ch = CFG["optical_channels"]; p_drop = CFG["modality_dropout_p"]


def iou_of(logits, labels):
    up = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    pr = up.argmax(1); tp = ((pr == 1) & (labels == 1)).sum().float(); fp = ((pr == 1) & (labels == 0)).sum().float(); fn = ((pr == 0) & (labels == 1)).sum().float()
    return (tp / (tp + fp + fn + 1e-6)).item()


def evaluate(loader, mask):
    tp = fp = fn = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            for c in mask: x[:, c] = 0.0
            lg = F.interpolate(model(pixel_values=x).logits, size=(512, 512), mode="bilinear", align_corners=False)
            p = lg.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    return tp / (tp + fp + fn + 1e-9), 2 * tp / (2 * tp + fp + fn + 1e-9), tp / (tp + fp + 1e-9), tp / (tp + fn + 1e-9)


os.makedirs("outputs/results", exist_ok=True)
best, wait, hist = 0.0, 0, []
ckpt_path = f"outputs/best_segformer_flood_dropout_{TAG}.pt"
for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time(); model.train(); losses = []
    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()
        if torch.rand(1).item() < p_drop:
            for c in opt_ch: x[:, c] = 0.0
        optimizer.zero_grad()
        with autocast(enabled=CFG["mixed_precision"]):
            loss = criterion(model(pixel_values=x).logits, y)
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); losses.append(loss.item())
    model.eval(); v_full, v_sar = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.cuda(), y.cuda(); v_full.append(iou_of(model(pixel_values=x).logits, y))
            for c in opt_ch: x[:, c] = 0.0
            v_sar.append(iou_of(model(pixel_values=x).logits, y))
    scheduler.step(); vi, vs = float(np.mean(v_full)), float(np.mean(v_sar))
    hist.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_iou_full": vi, "val_iou_sar_only": vs})
    print(f"ep {epoch:2d} | loss {np.mean(losses):.4f} | val IoU full {vi:.4f} | SAR-only {vs:.4f} | {time.time()-t0:.0f}s" + (" *** BEST" if vi > best else ""))
    if vi > best:
        best, wait = vi, 0
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_iou": vi, "iou_sar_only": vs, "config": CFG}, ckpt_path)
    else:
        wait += 1
        if wait >= CFG["patience"]:
            print("early stopping"); break

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False); model.load_state_dict(ck["model_state_dict"])
full = evaluate(test_loader, []); sar = evaluate(test_loader, opt_ch)
res = {"seed": SEED, "best_epoch": ck["epoch"], "best_val_iou": round(best, 4),
       "test_full": dict(zip(["iou", "f1", "precision", "recall"], [round(v, 4) for v in full])),
       "test_sar_only_all_optical_masked": dict(zip(["iou", "f1", "precision", "recall"], [round(v, 4) for v in sar])),
       "masked_channels": "3-19 (13 S2 bands + NDVI, NDWI, MNDWI, EVI)"}
json.dump(res, open(f"outputs/results/results_flood_dropout_{TAG}.json", "w"), indent=2)
json.dump(hist, open(f"outputs/results/history_flood_dropout_{TAG}.json", "w"), indent=2)
print(json.dumps(res, indent=2))

