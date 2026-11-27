# src/train/train_flood_full_modality_dropout.py
import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time
import json
import wandb
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch, DiceFocalLoss

# ── Config ────────────────────────────────────────────────
CFG = {
    "model"                : "SegFormer-B2",
    "modality"             : "Full-22ch-with-modality-dropout",
    "dataset"              : "Sen1Floods11",
    "batch_size"           : 4,
    "epochs"               : 60,
    "lr_backbone"          : 6e-6,
    "lr_head"              : 6e-5,
    "weight_decay"         : 0.01,
    "patience"             : 12,
    "num_workers"          : 0,
    "mixed_precision"      : True,
    "modality_dropout_p"   : 0.3,
    "optical_channels"     : list(range(5, 18)),
}


def apply_modality_dropout(imgs, p=0.3, optical_channels=None):
    """
    Modality-dropout: zero les canaux optiques avec probabilité p
    VERSION CORRIGÉE
    """
    if optical_channels is None:
        optical_channels = list(range(5, 18))
    
    batch_size = imgs.shape[0]
    device = imgs.device
    
    # Masque aléatoire par batch (shape: (B,))
    batch_mask = torch.rand(batch_size, device=device) < p
    
    # Appliquer le dropout pour chaque canal optique
    for c in optical_channels:
        # Pour les batchs où mask=True, mettre le canal à zéro
        imgs[batch_mask, c, :, :] = 0
    
    return imgs, batch_mask


# ── wandb ─────────────────────────────────────────────────
wandb.init(project="mhia-vlm", name="flood-full-modality-dropout", config=CFG)

# ── Data ──────────────────────────────────────────────────
train_ds = Sen1Floods11FullDataset("train")
val_ds   = Sen1Floods11FullDataset("val")
test_ds  = Sen1Floods11FullDataset("test")

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          shuffle=True,  num_workers=CFG["num_workers"])
val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=CFG["num_workers"])

# ── Modèle ────────────────────────────────────────────────
model     = build_segformer_22ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
optimizer = AdamW([
    {"params": list(model.segformer.parameters()), "lr": CFG["lr_backbone"]},
    {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"]},
], weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)
scaler    = GradScaler(enabled=CFG["mixed_precision"])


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


# ── Boucle ────────────────────────────────────────────────
best_val_iou   = 0.0
patience_count = 0

print("=" * 80)
print("Entraînement Flood-Full avec MODALITY-DROPOUT (p=0.3)")
print("=" * 80)
print(f"{'Ep':>3} | {'Train Loss':>10} | {'Val Loss':>9} | "
      f"{'Val IoU':>7} | {'Val F1':>6} | {'Val Rec':>7} | {'Drop%':>6} | {'Time':>6}")
print("-" * 80)

for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()
    epoch_dropped = 0
    epoch_batches = 0

    # — Train avec MODALITY-DROPOUT —
    model.train()
    train_losses = []
    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        
        # 🔥 MODALITY-DROPOUT 🔥
        imgs, dropped_mask = apply_modality_dropout(
            imgs, 
            p=CFG["modality_dropout_p"],
            optical_channels=CFG["optical_channels"]
        )
        
        epoch_batches += imgs.shape[0]
        epoch_dropped += dropped_mask.sum().item()
        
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

    dropout_percentage = (epoch_dropped / epoch_batches) * 100 if epoch_batches > 0 else 0

    # — Validation —
    model.eval()
    val_losses, ious, f1s, recs = [], [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            with autocast(enabled=CFG["mixed_precision"]):
                logits = model(pixel_values=imgs).logits
                val_losses.append(criterion(logits, labels).item())
            iou, f1, rec, _ = compute_metrics(logits, labels)
            ious.append(iou); f1s.append(f1); recs.append(rec)

    scheduler.step()

    tr_loss  = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou  = np.mean(ious)
    val_f1   = np.mean(f1s)
    val_rec  = np.mean(recs)
    elapsed  = time.time() - t0

    wandb.log({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
               "val_iou": val_iou, "val_f1": val_f1, "val_recall": val_rec,
               "dropout_percentage": dropout_percentage})

    print(f"{epoch:>3} | {tr_loss:>10.4f} | {val_loss:>9.4f} | "
          f"{val_iou:>7.3f} | {val_f1:>6.3f} | {val_rec:>7.3f} | {dropout_percentage:>5.1f}% | {elapsed:>5.1f}s")

    if val_iou > best_val_iou:
        best_val_iou = val_iou
        torch.save(model.state_dict(), "outputs/best_segformer_flood_full_modality_dropout.pt")
        print(f"    *** Meilleur modele — IoU={val_iou:.3f} ***")
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= CFG["patience"]:
            print(f"\nEarly stopping epoch {epoch}")
            break

# ── Test set final ────────────────────────────────────────
print("\nEvaluation sur test set...")
model.load_state_dict(torch.load("outputs/best_segformer_flood_full_modality_dropout.pt"))
model.eval()
test_loader = DataLoader(test_ds, batch_size=4,
                         shuffle=False, num_workers=0)

all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(512,512),
                                  mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        all_tp += ((preds==1) & (labels==1)).sum().item()
        all_fp += ((preds==1) & (labels==0)).sum().item()
        all_fn += ((preds==0) & (labels==1)).sum().item()

test_iou  = all_tp / (all_tp + all_fp + all_fn + 1e-6)
test_f1   = 2*all_tp / (2*all_tp + all_fp + all_fn + 1e-6)
test_prec = all_tp / (all_tp + all_fp + 1e-6)
test_rec  = all_tp / (all_tp + all_fn + 1e-6)

print("\n" + "=" * 55)
print("   RESULTATS TEST SET — Flood-Full avec Modality-Dropout")
print("=" * 55)
print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
print(f"   Precision : {test_prec:.4f}  ({test_prec*100:.1f}%)")
print(f"   Recall    : {test_rec:.4f}  ({test_rec*100:.1f}%)")
print("=" * 55)

# Comparaison
print("\n" + "=" * 55)
print("   COMPARAISON AVEC MODÈLE SANS MODALITY-DROPOUT")
print("=" * 55)
print("Sans modality-dropout : IoU = 0.787")
print(f"Avec modality-dropout : IoU = {test_iou:.4f}")
print(f"Différence : {test_iou - 0.787:+.4f}")
print("=" * 55)

wandb.summary["test_iou"] = test_iou
wandb.summary["test_f1"] = test_f1
wandb.summary["test_precision"] = test_prec
wandb.summary["test_recall"] = test_rec
wandb.finish()

# Sauvegarder
results = {
    "model": "SegFormer-B2",
    "modality": "Full-22ch-with-modality-dropout",
    "dataset": "Sen1Floods11",
    "modality_dropout_p": CFG["modality_dropout_p"],
    "test_iou": round(test_iou, 4),
    "test_f1": round(test_f1, 4),
    "test_precision": round(test_prec, 4),
    "test_recall": round(test_rec, 4),
    "best_val_iou": round(best_val_iou, 4),
    "comparison_without_dropout": 0.787,
    "improvement": round(test_iou - 0.787, 4),
}
with open("outputs/results/results_flood_full_modality_dropout.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Résultats sauvegardés")