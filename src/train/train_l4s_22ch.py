"""
Training Landslide4Sense — SegFormer-B2 22ch MHIA-VLM
Utilise le même modèle que Flood-Full (build_segformer_22ch)
"""
import sys, os, time, json
sys.path.insert(0, '.')

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import wandb

from src.data.dataset_l4s_22ch import L4S22Dataset
from src.models.segformer_22ch import build_segformer_22ch, DiceFocalLoss

CFG = {
    "model":           "SegFormer-B2",
    "modality":        "22ch-L4S",
    "dataset":         "Landslide4Sense",
    "batch_size":      8,
    "epochs":          60,
    "lr_backbone":     6e-6,
    "lr_head":         6e-5,
    "weight_decay":    0.01,
    "patience":        15,
    "num_workers":     0,
    "mixed_precision": True,
    "seed":            42,
}

os.makedirs("outputs/results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
torch.manual_seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")

def compute_metrics(logits, masks, eps=1e-6):
    logits_up = F.interpolate(logits, size=masks.shape[-2:],
                              mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    tp = ((preds==1) & (masks==1)).sum().float()
    fp = ((preds==1) & (masks==0)).sum().float()
    fn = ((preds==0) & (masks==1)).sum().float()
    iou  = tp / (tp + fp + fn + eps)
    f1   = 2*tp / (2*tp + fp + fn + eps)
    rec  = tp / (tp + fn + eps)
    prec = tp / (tp + fp + eps)
    return iou.item(), f1.item(), rec.item(), prec.item()

def main():
    wandb.init(project="mhia-vlm", name="landslide-l4s-22ch", config=CFG)

    # Dataset complet train + split 10% val interne
    full_train = L4S22Dataset('train', augment=True)
    test_ds    = L4S22Dataset('test',  augment=False)

    n_val   = int(0.1 * len(full_train))
    n_train = len(full_train) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    model     = build_segformer_22ch().to(DEVICE)
    criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
    optimizer = AdamW([
        {"params": list(model.segformer.parameters()),   "lr": CFG["lr_backbone"]},
        {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"]},
    ], weight_decay=CFG["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)
    scaler    = torch.amp.GradScaler('cuda', enabled=CFG["mixed_precision"])

    best_val_iou   = 0.0
    patience_count = 0
    best_path      = "checkpoints/best_segformer_l4s_22ch.pt"

    print(f"\n{'Ep':>3} | {'TrLoss':>7} | {'TrIoU':>6} | {'VaLoss':>7} | {'VaIoU':>6} | {'Time':>6}")
    print("-" * 52)

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()

        # Train
        model.train()
        tr_loss, tr_iou = 0.0, 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=CFG["mixed_precision"]):
                logits = model(pixel_values=imgs).logits
                loss   = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item()
            iou, _, _, _ = compute_metrics(logits.detach(), masks)
            tr_iou += iou

        # Val
        model.eval()
        va_loss, va_iou = 0.0, 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                with torch.amp.autocast('cuda', enabled=CFG["mixed_precision"]):
                    logits = model(pixel_values=imgs).logits
                    va_loss += criterion(logits, masks).item()
                iou, _, _, _ = compute_metrics(logits, masks)
                va_iou += iou

        scheduler.step()
        n_tr, n_va = len(train_loader), len(val_loader)
        elapsed = time.time() - t0

        print(f"{epoch:>3} | {tr_loss/n_tr:>7.4f} | {tr_iou/n_tr:>6.4f} | "
              f"{va_loss/n_va:>7.4f} | {va_iou/n_va:>6.4f} | {elapsed:>5.1f}s")

        wandb.log({"epoch": epoch,
                   "train/loss": tr_loss/n_tr, "train/iou": tr_iou/n_tr,
                   "val/loss":   va_loss/n_va, "val/iou":   va_iou/n_va})

        if va_iou / n_va > best_val_iou:
            best_val_iou = va_iou / n_va
            patience_count = 0
            torch.save(model.state_dict(), best_path)
            print(f"    ✅ Best val_iou={best_val_iou:.4f}")
        else:
            patience_count += 1
            if patience_count >= CFG["patience"]:
                print(f"Early stopping epoch {epoch}")
                break

    # Test final
    print("\nÉvaluation test set...")
    model.load_state_dict(torch.load(best_path))
    model.eval()
    all_tp = all_fp = all_fn = 0
    with torch.no_grad():
        for imgs, masks in test_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits    = model(pixel_values=imgs).logits
            logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                      mode='bilinear', align_corners=False)
            preds = logits_up.argmax(dim=1)
            all_tp += ((preds==1) & (masks==1)).sum().item()
            all_fp += ((preds==1) & (masks==0)).sum().item()
            all_fn += ((preds==0) & (masks==1)).sum().item()

    test_iou  = all_tp / (all_tp + all_fp + all_fn + 1e-6)
    test_f1   = 2*all_tp / (2*all_tp + all_fp + all_fn + 1e-6)
    test_prec = all_tp / (all_tp + all_fp + 1e-6)
    test_rec  = all_tp / (all_tp + all_fn + 1e-6)

    print("=" * 50)
    print("   RÉSULTATS TEST — Landslide4Sense 22ch")
    print("=" * 50)
    print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
    print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
    print(f"   Precision : {test_prec:.4f}  ({test_prec*100:.1f}%)")
    print(f"   Recall    : {test_rec:.4f}  ({test_rec*100:.1f}%)")
    print("=" * 50)

    results = {
        "model": "SegFormer-B2", "channels": 22,
        "dataset": "Landslide4Sense",
        "zero_channels": ["delta_VV", "delta_VH", "delta_NDWI",
                          "delta_NDVI", "delta_BSI", "flow_acc", "curvature"],
        "test_iou":       round(test_iou,  4),
        "test_f1":        round(test_f1,   4),
        "test_precision": round(test_prec, 4),
        "test_recall":    round(test_rec,  4),
        "best_val_iou":   round(best_val_iou, 4),
    }
    with open("outputs/results/results_l4s_22ch.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Résultats → outputs/results/results_l4s_22ch.json")
    wandb.finish()

if __name__ == "__main__":
    main()