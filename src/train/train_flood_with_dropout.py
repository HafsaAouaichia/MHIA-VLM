# src/train/train_flood_with_dropout.py
"""
Identique au script original (IoU=0.787) + modality dropout p=0.3
Seule différence : 4 lignes ajoutées dans la boucle train.
"""
import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time, json

from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch, DiceFocalLoss

# ── Config — IDENTIQUE à l'original ──────────────────────
CFG = {
    "model"          : "SegFormer-B2",
    "modality"       : "Full-22ch-ModalityDropout",
    "dataset"        : "Sen1Floods11",
    "batch_size"     : 4,
    "epochs"         : 60,
    "lr_backbone"    : 6e-6,
    "lr_head"        : 6e-5,
    "weight_decay"   : 0.01,
    "patience"       : 12,
    "num_workers"    : 0,
    "mixed_precision": True,
    # ── NOUVEAU ──────────────────────────────────────────
    "modality_dropout_p" : 0.30,
    "optical_channels"   : list(range(5, 18)),  # Ch 5-17 : optique+indices+delta
}

# ── Data ─────────────────────────────────────────────────
train_ds = Sen1Floods11FullDataset("train")
val_ds   = Sen1Floods11FullDataset("val")
test_ds  = Sen1Floods11FullDataset("test")

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=0)

# ── Modèle — IDENTIQUE ───────────────────────────────────
model     = build_segformer_22ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
optimizer = AdamW([
    {"params": list(model.segformer.parameters()),   "lr": CFG["lr_backbone"]},
    {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"]},
], weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)
scaler    = GradScaler(enabled=CFG["mixed_precision"])

# ── Métriques — IDENTIQUE ────────────────────────────────
def compute_metrics(logits, labels):
    logits_up = F.interpolate(logits, size=labels.shape[-2:],
                               mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    tp = ((preds==1) & (labels==1)).sum().float()
    fp = ((preds==1) & (labels==0)).sum().float()
    fn = ((preds==0) & (labels==1)).sum().float()
    iou  = tp / (tp + fp + fn + 1e-6)
    f1   = 2*tp / (2*tp + fp + fn + 1e-6)
    rec  = tp / (tp + fn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    return iou.item(), f1.item(), rec.item(), prec.item()

# ── Boucle ───────────────────────────────────────────────
best_val_iou   = 0.0
patience_count = 0
history        = []
dropout_p      = CFG["modality_dropout_p"]
opt_ch         = CFG["optical_channels"]

print(f"Modality dropout : p={dropout_p}, canaux={opt_ch[0]}–{opt_ch[-1]}")
print(f"{'Ep':>3} | {'TrLoss':>8} | {'VaLoss':>8} | "
      f"{'IoU_F':>7} | {'IoU_S':>7} | {'F1':>6} | {'Δconf':>7} | {'Time':>6}")
print("-" * 80)

for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()

    # ── TRAIN ─────────────────────────────────────────────
    model.train()
    train_losses = []
    n_dropout    = 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda()

        # ══ MODALITY DROPOUT — seule différence vs original ══
        if torch.rand(1).item() < dropout_p:
            for c in opt_ch:
                imgs[:, c, :, :] = 0.0
            n_dropout += 1
        # ═════════════════════════════════════════════════════

        optimizer.zero_grad()
        with autocast(enabled=CFG["mixed_precision"]):
            logits = model(pixel_values=imgs).logits
            loss   = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        train_losses.append(loss.item())

    # ── VAL mode complet ──────────────────────────────────
    model.eval()
    val_losses, ious, f1s, recs = [], [], [], []
    conf_full_list = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            with autocast(enabled=CFG["mixed_precision"]):
                logits = model(pixel_values=imgs).logits
                val_losses.append(criterion(logits, labels).item())
            iou, f1, rec, _ = compute_metrics(logits, labels)
            ious.append(iou); f1s.append(f1); recs.append(rec)
            probs = torch.softmax(
                F.interpolate(logits, size=labels.shape[-2:],
                              mode='bilinear', align_corners=False), dim=1)
            conf_full_list.append(probs.max(dim=1).values.mean().item())

    # ── VAL mode SAR-only ────────────────────────────────
    ious_sar, conf_sar_list = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            for c in opt_ch:
                imgs[:, c, :, :] = 0.0
            logits = model(pixel_values=imgs).logits
            iou, _, _, _ = compute_metrics(logits, labels)
            ious_sar.append(iou)
            probs = torch.softmax(
                F.interpolate(logits, size=labels.shape[-2:],
                              mode='bilinear', align_corners=False), dim=1)
            conf_sar_list.append(probs.max(dim=1).values.mean().item())

    scheduler.step()

    tr_loss  = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou  = np.mean(ious)
    iou_sar  = np.mean(ious_sar)
    val_f1   = np.mean(f1s)
    conf_f   = np.mean(conf_full_list)
    conf_s   = np.mean(conf_sar_list)
    delta    = conf_f - conf_s
    elapsed  = time.time() - t0

    history.append({
        "epoch": epoch, "train_loss": tr_loss,
        "val_loss": val_loss, "val_iou": val_iou,
        "iou_sar_only": iou_sar, "val_f1": val_f1,
        "conf_full": conf_f, "conf_sar": conf_s,
        "delta_conf": delta, "n_dropout": n_dropout,
    })

    print(f"{epoch:>3} | {tr_loss:>8.4f} | {val_loss:>8.4f} | "
          f"{val_iou:>7.4f} | {iou_sar:>7.4f} | {val_f1:>6.3f} | "
          f"{delta:>+7.4f} | {elapsed:>5.1f}s"
          + (" *** BEST" if val_iou > best_val_iou else ""))

    if val_iou > best_val_iou:
        best_val_iou = val_iou
        patience_count = 0
        torch.save({
            "model_state_dict"   : model.state_dict(),
            "epoch"              : epoch,
            "val_iou"            : val_iou,
            "iou_sar_only"       : iou_sar,
            "conf_full"          : conf_f,
            "conf_sar_only"      : conf_s,
            "delta_conf"         : delta,
            "modality_dropout_p" : dropout_p,
            "config"             : CFG,
        }, "outputs/best_segformer_flood_dropout.pt")
    else:
        patience_count += 1
        if patience_count >= CFG["patience"]:
            print(f"\nEarly stopping epoch {epoch}")
            break

# ── TEST SET ─────────────────────────────────────────────
print("\nEvaluation test set...")
ckpt = torch.load("outputs/best_segformer_flood_dropout.pt")
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0)

# Mode complet
all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(512,512),
                                  mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        all_tp += ((preds==1)&(labels==1)).sum().item()
        all_fp += ((preds==1)&(labels==0)).sum().item()
        all_fn += ((preds==0)&(labels==1)).sum().item()

test_iou  = all_tp / (all_tp + all_fp + all_fn + 1e-6)
test_f1   = 2*all_tp / (2*all_tp + all_fp + all_fn + 1e-6)

# Mode SAR-only
tp_s = fp_s = fn_s = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        for c in opt_ch:
            imgs[:, c, :, :] = 0.0
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(512,512),
                                  mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        tp_s += ((preds==1)&(labels==1)).sum().item()
        fp_s += ((preds==1)&(labels==0)).sum().item()
        fn_s += ((preds==0)&(labels==1)).sum().item()

test_iou_sar = tp_s / (tp_s + fp_s + fn_s + 1e-6)
test_f1_sar  = 2*tp_s / (2*tp_s + fp_s + fn_s + 1e-6)

print("=" * 50)
print("   RÉSULTATS FINAUX — POUR LE MÉMOIRE")
print("=" * 50)
print(f"   IoU  mode complet  : {test_iou:.4f}")
print(f"   F1   mode complet  : {test_f1:.4f}")
print(f"   IoU  mode SAR-only : {test_iou_sar:.4f}")
print(f"   F1   mode SAR-only : {test_f1_sar:.4f}")
print(f"   Dégradation IoU    : {test_iou - test_iou_sar:+.4f}")
print(f"   Best checkpoint    : epoch {ckpt['epoch']}")
print(f"   Δconf (val)        : {ckpt['delta_conf']:+.4f}")
print("=" * 50)

# Sauvegarde
os.makedirs("outputs/results", exist_ok=True)
results = {
    "model": "SegFormer-B2-ModalityDropout",
    "dropout_p": dropout_p,
    "test_iou_full"   : round(test_iou, 4),
    "test_f1_full"    : round(test_f1, 4),
    "test_iou_sar"    : round(test_iou_sar, 4),
    "test_f1_sar"     : round(test_f1_sar, 4),
    "best_val_iou"    : round(best_val_iou, 4),
    "best_epoch"      : ckpt["epoch"],
    "delta_conf_val"  : round(ckpt["delta_conf"], 4),
}
with open("outputs/results/results_flood_dropout.json", "w") as f:
    json.dump(results, f, indent=2)

with open("outputs/results/dropout_history.json", "w") as f:
    json.dump(history, f, indent=2)

print("Résultats sauvegardés.")