"""
Training Landslide-S12 — SegFormer-B2 22ch sur Sen12Landslides
Réutilise exactement le même build_segformer_22ch que Flood-Full (IoU=0.787)
"""
import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time, json
import wandb
from src.models.segformer_22ch import build_segformer_22ch, DiceFocalLoss

# ── Config ─────────────────────────────────────────────────────────────────────
# CFG = {
#     "model":            "SegFormer-B2",
#     "modality":         "Full-22ch",
#     "dataset":          "Sen12Landslides",
#     "data_dir":         "data/sen12landslides/preprocessed",
#     "out_dir":          "outputs",
#     "batch_size":       8,       # 6GB VRAM + patches 128x128 → 8 est safe
#     "epochs":           80,
#     "lr_backbone":      6e-6,
#     "lr_head":          6e-5,
#     "weight_decay":     0.01,
#     "patience":         20,
#     "num_workers":      0,       # Windows
#     "mixed_precision":  True,
#     "seed":             42,
# }

CFG = {
    "model":           "SegFormer-B2",
    "modality":        "Full-22ch",
    "dataset":         "Sen12Landslides",
    "data_dir":        "data/sen12landslides/preprocessed",
    "out_dir":         "outputs",
    "batch_size":      8,
    "epochs":          80,
    "lr_backbone":     6e-6,
    "lr_head":         6e-5,
    "weight_decay":    0.01,
    "patience":        20,
    "num_workers":     0,
    "mixed_precision": True,
    "seed":            42,
}

# "lr_backbone":  6e-5,   # était 6e-6 — 10x plus fort
# "lr_head":      6e-4,   # était 6e-5 — 10x plus fort
# "patience":     15,     # était 12

os.makedirs(CFG["out_dir"], exist_ok=True)
os.makedirs(f"{CFG['out_dir']}/results", exist_ok=True)
torch.manual_seed(CFG["seed"])
np.random.seed(CFG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")

# ── Dataset ────────────────────────────────────────────────────────────────────
class Sen12LandslideDataset(Dataset):
    def __init__(self, split, data_dir, augment=False):
        split_file = os.path.join(data_dir, f"{split}.txt")
        with open(split_file) as f:
            self.ids = [l.strip() for l in f if l.strip()]
        self.img_dir  = os.path.join(data_dir, "images")
        self.mask_dir = os.path.join(data_dir, "masks")
        self.augment  = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        pid  = self.ids[idx]
        img  = np.load(os.path.join(self.img_dir,  f"{pid}.npy"))  # (22,128,128)
        mask = np.load(os.path.join(self.mask_dir, f"{pid}.npy"))  # (128,128)

        img = np.nan_to_num(img, nan=0.0, posinf=3.0, neginf=-3.0)
        img = np.clip(img, -5.0, 5.0)

        if self.augment:
            if np.random.rand() > 0.5:
                img  = img[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            if np.random.rand() > 0.5:
                img  = img[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()
            k = np.random.randint(0, 4)
            if k > 0:
                img  = np.rot90(img,  k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()

        return torch.from_numpy(img).float(), torch.from_numpy(mask).long()

# ── Métriques — avec upscale correct ──────────────────────────────────────────
def compute_metrics(logits, labels):
    """logits: (B,2,H/4,W/4)  labels: (B,128,128) — upscale avant argmax"""
    logits_up = F.interpolate(logits, size=labels.shape[-2:],
                              mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()
    iou  = tp / (tp + fp + fn + 1e-6)
    f1   = 2*tp / (2*tp + fp + fn + 1e-6)
    rec  = tp / (tp + fn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    return iou.item(), f1.item(), rec.item(), prec.item()

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    wandb.init(project="mhia-vlm", name="landslide-s12-22ch-v2", config=CFG)

    train_ds = Sen12LandslideDataset("train", CFG["data_dir"], augment=True)
    val_ds   = Sen12LandslideDataset("val",   CFG["data_dir"], augment=False)
    test_ds  = Sen12LandslideDataset("test",  CFG["data_dir"], augment=False)

    mask_files = [os.path.join(CFG["data_dir"], "masks", f"{pid}.npy")
              for pid in train_ds.ids]
    weights = np.array([
       10.0 if np.load(f).max() > 0 else 1.0
       for f in mask_files
    ], dtype=np.float32)
    sampler = torch.utils.data.WeightedRandomSampler(
      weights=weights,
      num_samples=len(weights),
      replacement=True,
   )


    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # Même modèle que Flood-Full — poids pré-entraînés + init intelligente 22ch
    model     = build_segformer_22ch().to(DEVICE)
    criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
    optimizer = AdamW([
        {"params": list(model.segformer.parameters()),   "lr": CFG["lr_backbone"]},
        {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"]},
    ], weight_decay=CFG["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)
    scaler    = GradScaler(enabled=CFG["mixed_precision"])

    best_val_iou   = 0.0
    patience_count = 0
    best_path      = os.path.join(CFG["out_dir"], "best_segformer_landslide_s12.pt")

    print(f"\n{'Ep':>3} | {'TrainLoss':>9} | {'ValLoss':>8} | "
          f"{'ValIoU':>7} | {'ValF1':>6} | {'ValRec':>7} | {'Time':>6}")
    print("-" * 68)

    for epoch in range(1, CFG["epochs"] + 1):
        t0 = time.time()

        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_losses = []
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            with autocast(enabled=CFG["mixed_precision"]):
                logits = model(pixel_values=imgs).logits
                loss   = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.item())

        # ── Val ────────────────────────────────────────────────────────────
        model.eval()
        val_losses, ious, f1s, recs = [], [], [], []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                with autocast(enabled=CFG["mixed_precision"]):
                    logits = model(pixel_values=imgs).logits
                    val_losses.append(criterion(logits, masks).item())
                iou, f1, rec, _ = compute_metrics(logits, masks)
                ious.append(iou); f1s.append(f1); recs.append(rec)

        scheduler.step()

        tr_loss  = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_iou  = np.mean(ious)
        val_f1   = np.mean(f1s)
        val_rec  = np.mean(recs)
        elapsed  = time.time() - t0

        wandb.log({"epoch": epoch, "train/loss": tr_loss,
                   "val/loss": val_loss, "val/iou": val_iou,
                   "val/f1": val_f1, "val/recall": val_rec,
                   "lr": scheduler.get_last_lr()[0]})

        print(f"{epoch:>3} | {tr_loss:>9.4f} | {val_loss:>8.4f} | "
              f"{val_iou:>7.4f} | {val_f1:>6.4f} | {val_rec:>7.4f} | {elapsed:>5.1f}s")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            patience_count = 0
            torch.save(model.state_dict(), best_path)
            print(f"    ✅ Meilleur modèle — val_iou={val_iou:.4f}")
        else:
            patience_count += 1
            if patience_count >= CFG["patience"]:
                print(f"\nEarly stopping epoch {epoch}")
                break

    # ── Test final ─────────────────────────────────────────────────────────
    print("\nÉvaluation sur test set...")
    model.load_state_dict(torch.load(best_path))
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"],
                             shuffle=False, num_workers=0)

    all_tp = all_fp = all_fn = 0
    with torch.no_grad():
        for imgs, masks in test_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits    = model(pixel_values=imgs).logits
            logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                      mode='bilinear', align_corners=False)
            preds = logits_up.argmax(dim=1)
            all_tp += ((preds == 1) & (masks == 1)).sum().item()
            all_fp += ((preds == 1) & (masks == 0)).sum().item()
            all_fn += ((preds == 0) & (masks == 1)).sum().item()

    test_iou  = all_tp / (all_tp + all_fp + all_fn + 1e-6)
    test_f1   = 2*all_tp / (2*all_tp + all_fp + all_fn + 1e-6)
    test_prec = all_tp / (all_tp + all_fp + 1e-6)
    test_rec  = all_tp / (all_tp + all_fn + 1e-6)

    print("=" * 50)
    print("   RÉSULTATS TEST — Landslide-S12 22ch")
    print("=" * 50)
    print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
    print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
    print(f"   Precision : {test_prec:.4f}  ({test_prec*100:.1f}%)")
    print(f"   Recall    : {test_rec:.4f}  ({test_rec*100:.1f}%)")
    print("=" * 50)

    wandb.summary.update({"test_iou": test_iou, "test_f1": test_f1,
                           "test_precision": test_prec, "test_recall": test_rec})
    wandb.finish()

    results = {
        "model": "SegFormer-B2", "modality": "Full-22ch",
        "dataset": "Sen12Landslides",
        "test_iou":       round(test_iou,  4),
        "test_f1":        round(test_f1,   4),
        "test_precision": round(test_prec, 4),
        "test_recall":    round(test_rec,  4),
        "best_val_iou":   round(best_val_iou, 4),
    }
    out_json = f"{CFG['out_dir']}/results/results_landslide_s12.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Résultats sauvegardés → {out_json}")

if __name__ == "__main__":
    main()