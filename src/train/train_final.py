import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import time
import json
import glob
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# DATASET RAPIDE (utilise tes données préprocessées)
# ============================================================
class Sen12Preprocessed(Dataset):
    def __init__(self, root_dir, normalize=True):
        self.images = sorted(glob.glob(f'{root_dir}/images/*.npy'))
        self.normalize = normalize
        print(f"✓ {len(self.images)} patches chargés")
        
        # Calculer stats globales pour normalisation
        if normalize:
            self._compute_global_stats()
    
    def _compute_global_stats(self, max_samples=500):
        """Calcule mean/std global sur les premiers patches"""
        stats_file = os.path.dirname(self.images[0]) + "/norm_stats.npy"
        if os.path.exists(stats_file):
            stats = np.load(stats_file, allow_pickle=True).item()
            self.global_mean = stats['mean']
            self.global_std = stats['std']
            print(f"✓ Stats chargées: mean={self.global_mean[0,0,0,0]:.2f}, std={self.global_std[0,0,0,0]:.2f}")
            return
        
        print("Calcul des stats de normalisation...")
        all_imgs = []
        for i in range(min(max_samples, len(self.images))):
            img = np.load(self.images[i])
            all_imgs.append(img)
        all_imgs = np.stack(all_imgs)
        self.global_mean = np.mean(all_imgs, axis=(0,2,3), keepdims=True)
        self.global_std = np.std(all_imgs, axis=(0,2,3), keepdims=True) + 1e-8
        np.save(stats_file, {'mean': self.global_mean, 'std': self.global_std})
        print(f"✓ Stats calculées")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = np.load(self.images[idx])
        mask_path = self.images[idx].replace('images', 'masks')
        mask = np.load(mask_path)
        
        # Normalisation
        if self.normalize:
            img = (img - self.global_mean) / self.global_std
        
        # Nettoyage final
        img = np.clip(img, -5, 5)
        img = np.nan_to_num(img, nan=0.0)
        
        return torch.tensor(img, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)

# ============================================================
# MODÈLE SEGFORMER 22 CANAUX (ton modèle)
# ============================================================
from transformers import SegformerForSemanticSegmentation

def build_segformer_22ch():
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        id2label={0: "no_landslide", 1: "landslide"},
        label2id={"no_landslide": 0, "landslide": 1},
        ignore_mismatched_sizes=True,
    )
    
    # Modifier la première convolution pour 22 canaux
    patch_emb = model.segformer.encoder.patch_embeddings[0]
    old_conv = patch_emb.proj
    new_conv = nn.Conv2d(22, old_conv.out_channels,
                         kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride,
                         padding=old_conv.padding,
                         bias=old_conv.bias is not None)
    
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = old_conv.weight[:, :3, :, :]
        mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
        for c in range(3, 22):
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
        
        # Dice Loss
        pred_soft = torch.softmax(pred, dim=1)[:, 1]
        target_float = target.float()
        intersection = (pred_soft * target_float).sum()
        dice = (2. * intersection + 1) / (pred_soft.sum() + target_float.sum() + 1)
        dice_loss = 1 - dice
        
        # Focal Loss
        ce = F.cross_entropy(pred, target.long(), reduction='none')
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma * ce).mean()
        
        return self.alpha * dice_loss + (1 - self.alpha) * focal

# ============================================================
# CONFIGURATION
# ============================================================
CFG = {
    "batch_size": 8,
    "epochs": 50,
    "lr": 1e-4,
    "weight_decay": 0.01,
    "patience": 10,
    "num_workers": 0,
}

# ============================================================
# DATA
# ============================================================
print("Chargement dataset...")
full_ds = Sen12Preprocessed('data/sen12landslides/preprocessed', normalize=True)

total = len(full_ds)
train_size = int(0.75 * total)
val_size = int(0.15 * total)
test_size = total - train_size - val_size

train_ds, val_ds, test_ds = random_split(full_ds, [train_size, val_size, test_size],
                                         generator=torch.Generator().manual_seed(42))

print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=CFG["num_workers"])
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"])
test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"])

# ============================================================
# MODÈLE
# ============================================================
print("Construction du modèle...")
model = build_segformer_22ch().cuda()
criterion = DiceFocalLoss(alpha=0.5, gamma=2.0)
optimizer = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"], eta_min=1e-7)

def compute_metrics(logits, labels):
    logits_up = F.interpolate(logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    labels = labels.long()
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
best_val_iou = 0.0
patience_count = 0
os.makedirs("outputs", exist_ok=True)

print(f"\n{'Ep':>3} | {'Train Loss':>10} | {'Val Loss':>9} | {'Val IoU':>7} | {'Val F1':>6} | {'Val Rec':>7} | {'Time':>6}")
print("-" * 72)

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
    val_losses, ious, f1s, recs = [], [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.cuda(), labels.cuda()
            logits = model(pixel_values=imgs).logits
            val_losses.append(criterion(logits, labels).item())
            iou, f1, rec = compute_metrics(logits, labels)
            ious.append(iou)
            f1s.append(f1)
            recs.append(rec)
    
    scheduler.step()
    
    tr_loss = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou = np.mean(ious)
    val_f1 = np.mean(f1s)
    val_rec = np.mean(recs)
    elapsed = time.time() - t0
    
    print(f"{epoch:>3} | {tr_loss:>10.4f} | {val_loss:>9.4f} | {val_iou:>7.3f} | {val_f1:>6.3f} | {val_rec:>7.3f} | {elapsed:>5.1f}s")
    
    if val_iou > best_val_iou:
        best_val_iou = val_iou
        torch.save(model.state_dict(), "outputs/best_segformer_landslide_s12.pt")
        print(f"    *** Meilleur modèle — IoU={val_iou:.3f} ***")
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= CFG["patience"]:
            print(f"\nEarly stopping epoch {epoch}")
            break

# ============================================================
# TEST FINAL
# ============================================================
print("\nEvaluation test set...")
model.load_state_dict(torch.load("outputs/best_segformer_landslide_s12.pt"))
model.eval()

all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(128,128), mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        all_tp += ((preds == 1) & (labels == 1)).sum().item()
        all_fp += ((preds == 1) & (labels == 0)).sum().item()
        all_fn += ((preds == 0) & (labels == 1)).sum().item()

test_iou = all_tp / (all_tp + all_fp + all_fn + 1e-6)
test_f1 = 2 * all_tp / (2 * all_tp + all_fp + all_fn + 1e-6)
test_prec = all_tp / (all_tp + all_fp + 1e-6)
test_rec = all_tp / (all_tp + all_fn + 1e-6)

print("=" * 45)
print("   RÉSULTATS TEST — Landslide S12 22 canaux")
print("=" * 45)
print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
print(f"   Precision : {test_prec:.4f}")
print(f"   Recall    : {test_rec:.4f}")
print("=" * 45)

results = {
    "model": "SegFormer-B2", "modality": "S12Landslides-22ch",
    "test_iou": round(test_iou, 4), "test_f1": round(test_f1, 4),
    "test_precision": round(test_prec, 4), "test_recall": round(test_rec, 4),
}
with open("outputs/results_landslide_s12.json", "w") as f:
    json.dump(results, f, indent=2)
print("Résultats sauvegardés dans outputs/results_landslide_s12.json")