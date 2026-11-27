# train_landslide_s12_full.py
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import glob

from src.models.segformer_landslide import build_segformer_22ch, DiceFocalLoss

# =====================================================
# CONFIG
# =====================================================


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MIXED_PRECISION = True
BATCH_SIZE = 8        # était 16 — batches plus petits = meilleure généralisation
EPOCHS     = 80
LR         = 6e-5     # était 1e-4 — 3x plus faible
NUM_WORKERS = 0
PATIENCE   = 20

IMG_DIR = "data/sen12landslides/preprocessed/images"
MASK_DIR = "data/sen12landslides/preprocessed/masks"

# =====================================================
# DATASET
# =====================================================
# class LandslideDataset(Dataset):
#     def __init__(self, img_paths, mask_paths):
#         self.img_paths = img_paths
#         self.mask_paths = mask_paths

#     def __len__(self):
#         return len(self.img_paths)

#     def __getitem__(self, idx):
#         img = np.load(self.img_paths[idx]).astype(np.float32)
#         mask = np.load(self.mask_paths[idx]).astype(np.int64)

#         for c in range(img.shape[0]):
#             mu, std = img[c].mean(), img[c].std()
#             if std > 1e-6:
#                 img[c] = np.clip((img[c] - mu) / std, -5, 5)

#         return torch.from_numpy(img), torch.from_numpy(mask)

class LandslideDataset(Dataset):
    def __init__(self, img_paths, mask_paths, augment=False):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.augment    = augment

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img  = np.load(self.img_paths[idx]).astype(np.float32)
        mask = np.load(self.mask_paths[idx]).astype(np.int64)

        img = np.nan_to_num(img, nan=0.0, posinf=3.0, neginf=-3.0)
        img = np.clip(img, -5.0, 5.0)

        if self.augment:
            # Flip horizontal
            if np.random.rand() > 0.5:
                img  = img[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            # Flip vertical
            if np.random.rand() > 0.5:
                img  = img[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()
            # Rotation 90°
            k = np.random.randint(0, 4)
            if k > 0:
                img  = np.rot90(img,  k, axes=(1,2)).copy()
                mask = np.rot90(mask, k, axes=(0,1)).copy()

        return torch.from_numpy(img), torch.from_numpy(mask)
    
# =====================================================
# METRICS - CORRIGÉE
# =====================================================
def compute_metrics(pred, target, eps=1e-6):
    # Resize logits to target size AVANT argmax
    if pred.shape[-2:] != target.shape[-2:]:
        pred = torch.nn.functional.interpolate(
            pred, 
            size=target.shape[-2:], 
            mode="bilinear", 
            align_corners=False
        )
    
    pred = pred.argmax(dim=1)
    
    tp = ((pred == 1) & (target == 1)).sum().float()
    fp = ((pred == 1) & (target == 0)).sum().float()
    fn = ((pred == 0) & (target == 1)).sum().float()

    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)

    return {
        "IoU": iou.item(),
        "Dice": dice.item(),
        "Precision": precision.item(),
        "Recall": recall.item()
    }

# =====================================================
# TRAINING
# =====================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss = 0
    metrics_sum = {"IoU": 0, "Dice": 0, "Precision": 0, "Recall": 0}

    for imgs, masks in tqdm(loader, desc="Training"):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

        with torch.autocast(device_type=DEVICE, enabled=MIXED_PRECISION):
            logits = model(pixel_values=imgs).logits
            loss = criterion(logits, masks)

        optimizer.zero_grad()
        if MIXED_PRECISION:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        metrics = compute_metrics(logits.detach(), masks)
        for k in metrics_sum:
            metrics_sum[k] += metrics[k]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in metrics_sum.items()}

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss = 0
    metrics_sum = {"IoU": 0, "Dice": 0, "Precision": 0, "Recall": 0}

    for imgs, masks in tqdm(loader, desc="Validation"):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        logits = model(pixel_values=imgs).logits
        loss = criterion(logits, masks)

        total_loss += loss.item()
        metrics = compute_metrics(logits, masks)
        for k in metrics_sum:
            metrics_sum[k] += metrics[k]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in metrics_sum.items()}

# =====================================================
# MAIN
# =====================================================
def main():
    os.makedirs("checkpoints", exist_ok=True)

    # img_paths = sorted(glob.glob(f"{IMG_DIR}/*.npy"))
    # mask_paths = sorted(glob.glob(f"{MASK_DIR}/*.npy"))

    # assert len(img_paths) == len(mask_paths), f"Mismatch: {len(img_paths)} images vs {len(mask_paths)} masks"
    # print(f"Total patches: {len(img_paths)}")

    # n_total = len(img_paths)
    # n_train = int(0.7 * n_total)
    # n_val = int(0.15 * n_total)
    # n_test = n_total - n_train - n_val

    # train_imgs = img_paths[:n_train]
    # train_masks = mask_paths[:n_train]
    # val_imgs = img_paths[n_train:n_train+n_val]
    # val_masks = mask_paths[n_train:n_train+n_val]
    # test_imgs = img_paths[n_train+n_val:]
    # test_masks = mask_paths[n_train+n_val:]

    # print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

    # train_ds = LandslideDataset(train_imgs, train_masks)
    # val_ds = LandslideDataset(val_imgs, val_masks)

    # train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    # val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)



    img_paths = sorted(glob.glob(f"{IMG_DIR}/*.npy"))
    mask_paths = sorted(glob.glob(f"{MASK_DIR}/*.npy"))

    assert len(img_paths) == len(mask_paths), f"Mismatch: {len(img_paths)} images vs {len(mask_paths)} masks"
    print(f"Total patches: {len(img_paths)}")

    # Charger les splits géographiques (créés par create_splits_full.py)
    def load_split(split_name):
        txt = f"data/sen12landslides/preprocessed/{split_name}.txt"
        with open(txt, 'r') as f:
            ids = [l.strip() for l in f if l.strip()]
        imgs = [f"{IMG_DIR}/{i}.npy" for i in ids]
        masks = [f"{MASK_DIR}/{i}.npy" for i in ids]
        return imgs, masks

    train_imgs, train_masks = load_split("train")
    val_imgs, val_masks = load_split("val")
    test_imgs, test_masks = load_split("test")

    print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

    train_ds = LandslideDataset(train_imgs, train_masks, augment=True)
    val_ds   = LandslideDataset(val_imgs,   val_masks,   augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ... reste du code inchangé

    model = build_segformer_22ch().to(DEVICE)
    # criterion = DiceFocalLoss(alpha=0.6, gamma=2.0, pos_weight=10.0, smooth=10.0)
    criterion = DiceFocalLoss(alpha=0.6, gamma=2.0, pos_weight=5.0, smooth=1.0)
# pos_weight 10→5, smooth 10→1
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=MIXED_PRECISION)

    print(f"Device: {DEVICE}")
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    best_val_iou = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")


        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_metrics = validate(model, val_loader, criterion)

        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | IoU: {train_metrics['IoU']:.4f} | Dice: {train_metrics['Dice']:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | IoU: {val_metrics['IoU']:.4f} | Dice: {val_metrics['Dice']:.4f}")

        if val_metrics["IoU"] > best_val_iou:
            best_val_iou = val_metrics["IoU"]
            torch.save(model.state_dict(), "checkpoints/best_segformer_22ch.pth")
            print(f"✅ New best model: IoU={best_val_iou:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print(f"\n🏆 Best validation IoU: {best_val_iou:.4f}")

    print("\n=== Final Test Evaluation ===")
    test_ds = LandslideDataset(test_imgs, test_masks)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model.load_state_dict(torch.load("checkpoints/best_segformer_22ch.pth"))
    test_loss, test_metrics = validate(model, test_loader, criterion)

    print(f"Test IoU: {test_metrics['IoU']:.4f}")
    print(f"Test Dice: {test_metrics['Dice']:.4f}")
    print(f"Test Precision: {test_metrics['Precision']:.4f}")
    print(f"Test Recall: {test_metrics['Recall']:.4f}")

if __name__ == "__main__":
    main()