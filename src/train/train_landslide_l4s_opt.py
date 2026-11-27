import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import time
import json
import glob
import h5py
from sklearn.model_selection import train_test_split
import torchvision.transforms.functional as TF
import random
from transformers import SegformerForSemanticSegmentation

# ── Dataset avec augmentation ────────────────────────────
class Landslide4SenseDataset(Dataset):
    def __init__(self, img_paths, mask_paths, augment=False):
        self.img_paths  = img_paths
        self.mask_paths = mask_paths
        self.augment    = augment

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        with h5py.File(self.img_paths[idx], 'r') as f:
            img = f['img'][:].astype(np.float32)
        img = np.transpose(img, (2, 0, 1))  # (14, 128, 128)

        for c in range(img.shape[0]):
            ch = img[c]
            valid = ch[~np.isnan(ch)]
            if len(valid) > 0 and valid.std() > 1e-6:
                img[c] = (ch - valid.mean()) / (valid.std() + 1e-6)
        img = np.nan_to_num(img, nan=0.0)

        with h5py.File(self.mask_paths[idx], 'r') as f:
            mask = f['mask'][:].astype(np.int64)

        img_t  = torch.from_numpy(img)
        mask_t = torch.from_numpy(mask)

        # Augmentation (train seulement)
        if self.augment:
            if random.random() > 0.5:
                img_t  = torch.flip(img_t,  dims=[2])
                mask_t = torch.flip(mask_t, dims=[1])
            if random.random() > 0.5:
                img_t  = torch.flip(img_t,  dims=[1])
                mask_t = torch.flip(mask_t, dims=[0])
            k = random.randint(0, 3)
            if k > 0:
                img_t  = torch.rot90(img_t,  k, dims=[1, 2])
                mask_t = torch.rot90(mask_t, k, dims=[0, 1])

        return img_t, mask_t

# ── Modèle ────────────────────────────────────────────────
def build_segformer_14ch():
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    patch_emb = model.segformer.encoder.patch_embeddings[0]
    old_conv  = patch_emb.proj
    new_conv  = nn.Conv2d(14, old_conv.out_channels,
                          kernel_size=old_conv.kernel_size,
                          stride=old_conv.stride,
                          padding=old_conv.padding,
                          bias=old_conv.bias is not None)
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = old_conv.weight[:, :3, :, :]
        mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
        for c in range(3, 14):
            new_conv.weight[:, c:c+1, :, :] = mean_rgb
        if old_conv.bias is not None:
            new_conv.bias[:] = old_conv.bias[:]
    patch_emb.proj = new_conv
    return model

class DiceFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        if pred.shape[-1] != target.shape[-1]:
            pred = F.interpolate(pred, size=target.shape[-2:],
                                 mode='bilinear', align_corners=False)
        pred_soft = torch.softmax(pred, dim=1)[:, 1]
        target_f  = target.float()
        inter     = (pred_soft * target_f).sum()
        dice_loss = 1 - (2*inter + 1) / (pred_soft.sum() + target_f.sum() + 1)
        ce      = F.cross_entropy(pred, target.long(), reduction='none')
        pt      = torch.exp(-ce)
        focal   = ((1 - pt) ** self.gamma * ce).mean()
        return self.alpha * dice_loss + (1 - self.alpha) * focal

# ── Config ────────────────────────────────────────────────
CFG = {
    "batch_size"     : 16,
    "epochs"         : 80,
    "lr_backbone"    : 6e-6,   # backbone lent
    "lr_head"        : 6e-5,   # tête rapide
    "weight_decay"   : 0.01,
    "patience"       : 15,
    "mixed_precision": True,
}

# ── Data ──────────────────────────────────────────────────
BASE   = "data/L4S/TrainData"
images = sorted(glob.glob(f"{BASE}/img/*.h5"))
masks  = sorted(glob.glob(f"{BASE}/mask/*.h5"))
print(f"Total : {len(images)} images")

train_img, temp_img, train_mask, temp_mask = train_test_split(
    images, masks, test_size=0.2, random_state=42)
val_img, test_img, val_mask, test_mask = train_test_split(
    temp_img, temp_mask, test_size=0.5, random_state=42)
print(f"Train={len(train_img)} Val={len(val_img)} Test={len(test_img)}")

train_ds = Landslide4SenseDataset(train_img, train_mask, augment=True)
val_ds   = Landslide4SenseDataset(val_img,   val_mask,   augment=False)
test_ds  = Landslide4SenseDataset(test_img,  test_mask,  augment=False)

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=0)

# ── Modèle ────────────────────────────────────────────────
model     = build_segformer_14ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
scaler    = GradScaler(enabled=CFG["mixed_precision"])

# LR différencié backbone vs tête
optimizer = AdamW([
    {"params": list(model.segformer.parameters()),
     "lr": CFG["lr_backbone"]},
    {"params": list(model.decode_head.parameters()),
     "lr": CFG["lr_head"]},
], weight_decay=CFG["weight_decay"])

scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)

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
    return iou.item(), f1.item(), rec.item()

# ── Entraînement ──────────────────────────────────────────
best_iou   = 0.0
patience   = 0
os.makedirs("outputs", exist_ok=True)

print(f"\n{'Ep':>3} | {'Train Loss':>10} | {'Val Loss':>9} | "
      f"{'Val IoU':>7} | {'Val F1':>6} | {'Val Rec':>7} | {'Time':>6}")
print("-" * 72)

for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()

    model.train()
    train_losses = []
    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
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

    model.eval()
    val_losses, ious, f1s, recs = [], [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            with autocast(enabled=CFG["mixed_precision"]):
                logits = model(pixel_values=imgs).logits
                val_losses.append(criterion(logits, labels).item())
            iou, f1, rec = compute_metrics(logits, labels)
            ious.append(iou); f1s.append(f1); recs.append(rec)

    scheduler.step()

    tr_loss  = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou  = np.mean(ious)
    val_f1   = np.mean(f1s)
    val_rec  = np.mean(recs)
    elapsed  = time.time() - t0

    print(f"{epoch:>3} | {tr_loss:>10.4f} | {val_loss:>9.4f} | "
          f"{val_iou:>7.3f} | {val_f1:>6.3f} | {val_rec:>7.3f} | {elapsed:>5.1f}s")

    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), "outputs/best_landslide_l4s_v2.pt")
        print(f"    *** Meilleur modele — IoU={val_iou:.3f} ***")
        patience = 0
    else:
        patience += 1
        if patience >= CFG["patience"]:
            print(f"\nEarly stopping epoch {epoch}")
            break

# ── Test ─────────────────────────────────────────────────
print("\nEvaluation test set...")
model.load_state_dict(torch.load("outputs/best_landslide_l4s_v2.pt"))
model.eval()
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)

all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits    = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(128,128),
                                  mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        all_tp += ((preds==1) & (labels==1)).sum().item()
        all_fp += ((preds==1) & (labels==0)).sum().item()
        all_fn += ((preds==0) & (labels==1)).sum().item()

test_iou  = all_tp / (all_tp + all_fp + all_fn + 1e-6)
test_f1   = 2*all_tp / (2*all_tp + all_fp + all_fn + 1e-6)
test_prec = all_tp / (all_tp + all_fp + 1e-6)
test_rec  = all_tp / (all_tp + all_fn + 1e-6)

print("=" * 48)
print("   RESULTATS TEST — Landslide-14ch v2")
print("=" * 48)
print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
print(f"   Precision : {test_prec:.4f}  ({test_prec*100:.1f}%)")
print(f"   Recall    : {test_rec:.4f}  ({test_rec*100:.1f}%)")
print("=" * 48)

os.makedirs("outputs/results", exist_ok=True)
with open("outputs/results/results_landslide_14ch_v2.json", "w") as f:
    json.dump({
        "model"          : "SegFormer-B2",
        "modality"       : "Landslide-14ch-v2",
        "dataset"        : "Landslide4Sense",
        "test_iou"       : round(test_iou, 4),
        "test_f1"        : round(test_f1, 4),
        "test_precision" : round(test_prec, 4),
        "test_recall"    : round(test_rec, 4),
        "best_val_iou"   : round(best_iou, 4),
    }, f, indent=2)
print("Resultats sauvegardes.")