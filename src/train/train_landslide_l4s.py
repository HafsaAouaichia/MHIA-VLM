import sys, os
sys.path.insert(0, '.')

import torch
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

# ============================================================
# DATASET L4S
# ============================================================
class Landslide4SenseDataset(Dataset):
    def __init__(self, img_paths, mask_paths):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        with h5py.File(self.img_paths[idx], 'r') as f:
            img = f['img'][:].astype(np.float32)  # (128, 128, 14)
        img = np.transpose(img, (2, 0, 1))  # (14, 128, 128)
        
        # Normalisation par canal
        for c in range(img.shape[0]):
            ch = img[c]
            valid = ch[~np.isnan(ch)]
            if len(valid) > 0 and valid.std() > 1e-6:
                img[c] = (ch - valid.mean()) / (valid.std() + 1e-6)
        img = np.nan_to_num(img, nan=0.0)
        
        with h5py.File(self.mask_paths[idx], 'r') as f:
            mask = f['mask'][:].astype(np.int64)
        
        return torch.from_numpy(img), torch.from_numpy(mask)

# ============================================================
# MODÈLE SEGFORMER 14 CANAUX
# ============================================================
from transformers import SegformerForSemanticSegmentation
import torch.nn as nn

def build_segformer_14ch():
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    
    patch_emb = model.segformer.encoder.patch_embeddings[0]
    old_conv = patch_emb.proj
    new_conv = nn.Conv2d(14, old_conv.out_channels,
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
        target_float = target.float()
        intersection = (pred_soft * target_float).sum()
        dice = (2. * intersection + 1) / (pred_soft.sum() + target_float.sum() + 1)
        dice_loss = 1 - dice
        
        ce = F.cross_entropy(pred, target.long(), reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma * ce).mean()
        
        return self.alpha * dice_loss + (1 - self.alpha) * focal

# ============================================================
# CONFIGURATION
# ============================================================
CFG = {
    "batch_size": 16,
    "epochs": 60,
    "lr": 1e-4,
    "weight_decay": 0.01,
    "patience": 12,
}

# ============================================================
# CHARGEMENT DES DONNÉES
# ============================================================
print("Chargement des fichiers...")
BASE = "data/L4S/TrainData"
images = sorted(glob.glob(f"{BASE}/img/*.h5"))
masks = sorted(glob.glob(f"{BASE}/mask/*.h5"))

print(f"Total: {len(images)} images, {len(masks)} masks")

# Split 80/10/10
train_img, temp_img, train_mask, temp_mask = train_test_split(
    images, masks, test_size=0.2, random_state=42
)
val_img, test_img, val_mask, test_mask = train_test_split(
    temp_img, temp_mask, test_size=0.5, random_state=42
)

print(f"Train: {len(train_img)} | Val: {len(val_img)} | Test: {len(test_img)}")

train_ds = Landslide4SenseDataset(train_img, train_mask)
val_ds = Landslide4SenseDataset(val_img, val_mask)
test_ds = Landslide4SenseDataset(test_img, test_mask)

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True)
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False)
test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False)

# ============================================================
# MODÈLE
# ============================================================
print("Construction du modèle...")
model = build_segformer_14ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
optimizer = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)

def compute_metrics(logits, labels):
    logits_up = F.interpolate(logits, size=labels.shape[-2:],
                               mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()
    iou = tp / (tp + fp + fn + 1e-6)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    return iou.item(), f1.item(), rec.item()

# ============================================================
# ENTRAÎNEMENT
# ============================================================
best_iou = 0.0
patience = 0
os.makedirs("outputs", exist_ok=True)

print(f"\n{'Ep':>3} | {'Train Loss':>10} | {'Val Loss':>9} | {'Val IoU':>7} | {'Val F1':>6} | {'Time':>6}")
print("-" * 55)

for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()
    
    # Train
    model.train()
    train_losses = []
    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        optimizer.zero_grad()
        logits = model(pixel_values=imgs).logits
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    
    # Validation
    model.eval()
    val_losses, ious = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            logits = model(pixel_values=imgs).logits
            val_losses.append(criterion(logits, labels).item())
            iou, _, _ = compute_metrics(logits, labels)
            ious.append(iou)
    
    scheduler.step()
    
    tr_loss = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou = np.mean(ious)
    elapsed = time.time() - t0
    
    print(f"{epoch:>3} | {tr_loss:>10.4f} | {val_loss:>9.4f} | {val_iou:>7.3f} | {'?':>6} | {elapsed:>5.1f}s")
    
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(model.state_dict(), "outputs/best_landslide_l4s.pt")
        print(f"    *** Meilleur modèle — IoU={val_iou:.3f} ***")
        patience = 0
    else:
        patience += 1
        if patience >= CFG["patience"]:
            print(f"Early stopping à l'époque {epoch}")
            break

# Test final
print("\nÉvaluation sur le test set...")
model.load_state_dict(torch.load("outputs/best_landslide_l4s.pt"))
model.eval()

all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits = model(pixel_values=imgs).logits
        preds = F.interpolate(logits, size=(128,128), mode='bilinear', align_corners=False).argmax(dim=1)
        all_tp += ((preds == 1) & (labels == 1)).sum().item()
        all_fp += ((preds == 1) & (labels == 0)).sum().item()
        all_fn += ((preds == 0) & (labels == 1)).sum().item()

test_iou = all_tp / (all_tp + all_fp + all_fn + 1e-6)
print(f"\n✅ Test IoU: {test_iou:.4f} ({test_iou*100:.1f}%)")