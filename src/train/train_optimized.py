import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import time
import json
import glob
import random
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# DATASET AVEC NORMALISATION PAR CANAL + AUGMENTATIONS
# ============================================================
class Sen12PreprocessedOptimized(Dataset):
    def __init__(self, root_dir, augment=False):
        self.images = sorted(glob.glob(f'{root_dir}/images/*.npy'))
        self.augment = augment
        print(f"✓ {len(self.images)} patches chargés (augment={augment})")
        
        # Calcul des stats par canal (normalisation robuste)
        self._compute_channel_stats()
    
    def _compute_channel_stats(self, max_samples=500):
        """Calcule mean et std pour CHAQUE canal individuellement"""
        stats_file = os.path.dirname(self.images[0]) + "/channel_stats.npy"
        
        if os.path.exists(stats_file):
            stats = np.load(stats_file, allow_pickle=True).item()
            self.channel_mean = stats['mean']
            self.channel_std = stats['std']
            print(f"✓ Stats par canal chargées")
            print(f"  Mean range: [{self.channel_mean.min():.2f}, {self.channel_mean.max():.2f}]")
            return
        
        print("Calcul des stats par canal...")
        all_imgs = []
        for i in range(min(max_samples, len(self.images))):
            img = np.load(self.images[i], allow_pickle=True)
            all_imgs.append(img)
        
        all_imgs = np.stack(all_imgs)  # (N, 22, 128, 128)
        
        # Calculer mean/std sur les dimensions (N, H, W) pour chaque canal
        self.channel_mean = np.mean(all_imgs, axis=(0, 2, 3))  # (22,)
        self.channel_std = np.std(all_imgs, axis=(0, 2, 3)) + 1e-8  # (22,)
        
        # Sauvegarder
        os.makedirs(os.path.dirname(stats_file), exist_ok=True)
        np.save(stats_file, {'mean': self.channel_mean, 'std': self.channel_std})
        
        print(f"✓ Stats par canal calculées")
        for c in range(min(5, 22)):
            print(f"  Canal {c}: mean={self.channel_mean[c]:.3f}, std={self.channel_std[c]:.3f}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = np.load(self.images[idx], allow_pickle=True)  # (22, 128, 128)
        mask = np.load(self.images[idx].replace('images', 'masks'), allow_pickle=True)  # (128, 128)
        
        # Assurer le bon type
        img = img.astype(np.float32)
        mask = mask.astype(np.float32)
        
        # ========== NORMALISATION PAR CANAL (Z-score) ==========
        for c in range(22):
            img[c] = (img[c] - self.channel_mean[c]) / self.channel_std[c]
        
        # Clipping pour éviter les valeurs extrêmes
        img = np.clip(img, -5, 5)
        
        # ========== AUGMENTATIONS (seulement en train) ==========
        if self.augment:
            img, mask = self._apply_augmentations(img, mask)
        
        return torch.tensor(img, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)
    
    def _apply_augmentations(self, img, mask):
        """Applique des augmentations de données"""
        
        # 1. Flip horizontal (50% de chance)
        if random.random() > 0.5:
            img = np.flip(img, axis=2).copy()  # flip sur x
            mask = np.flip(mask, axis=1).copy()
        
        # 2. Flip vertical (50% de chance)
        if random.random() > 0.5:
            img = np.flip(img, axis=1).copy()  # flip sur y
            mask = np.flip(mask, axis=0).copy()
        
        # 3. Rotation 90° (30% de chance)
        if random.random() > 0.7:
            k = random.choice([1, 2, 3])  # 90°, 180°, ou 270°
            img = np.rot90(img, k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
        
        # 4. Bruit gaussien (20% de chance, très faible)
        if random.random() > 0.8:
            noise = np.random.randn(*img.shape).astype(np.float32) * 0.05
            img = img + noise
        
        return img, mask


# ============================================================
# MODÈLE SEGFORMER 22 CANAUX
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
    new_conv = nn.Conv2d(
        22, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None
    )
    
    # Initialisation intelligente
    with torch.no_grad():
        # Copier les 3 premiers canaux (R, G, B)
        new_conv.weight[:, :3, :, :] = old_conv.weight[:, :3, :, :]
        # Pour les canaux restants (3-21), utiliser la moyenne des poids RGB
        mean_rgb = old_conv.weight.mean(dim=1, keepdim=True)
        for c in range(3, 22):
            new_conv.weight[:, c:c+1, :, :] = mean_rgb
        if old_conv.bias is not None:
            new_conv.bias[:] = old_conv.bias[:]
    
    patch_emb.proj = new_conv
    return model


class DiceFocalLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=2.0):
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
# CONFIGURATION OPTIMISÉE
# ============================================================
CFG = {
    "batch_size": 8,            # Réduit à 8 pour éviter OOM
    "epochs": 60,
    "lr": 3e-4,
    "weight_decay": 0.005,
    "patience": 15,
    "num_workers": 0,
}

# ============================================================
# MÉTRIQUES
# ============================================================
def compute_metrics(logits, labels):
    logits_up = F.interpolate(logits, size=labels.shape[-2:],
                               mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    labels = labels.long()
    
    tp = ((preds == 1) & (labels == 1)).sum().float()
    fp = ((preds == 1) & (labels == 0)).sum().float()
    fn = ((preds == 0) & (labels == 1)).sum().float()
    
    iou = tp / (tp + fp + fn + 1e-6)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    
    return iou.item(), f1.item(), precision.item(), recall.item()


# ============================================================
# DATA
# ============================================================
print("=" * 60)
print("CHARGEMENT DES DONNÉES")
print("=" * 60)

# Dataset avec augmentations pour le train
train_full = Sen12PreprocessedOptimized('data/sen12landslides/preprocessed', augment=True)
# Dataset sans augmentations pour val/test
val_full = Sen12PreprocessedOptimized('data/sen12landslides/preprocessed', augment=False)

total = len(train_full)
train_size = int(0.75 * total)
val_size = int(0.15 * total)
test_size = total - train_size - val_size

# Créer les splits
indices = list(range(total))
random.seed(42)
random.shuffle(indices)

train_idx = indices[:train_size]
val_idx = indices[train_size:train_size + val_size]
test_idx = indices[train_size + val_size:]

train_ds = torch.utils.data.Subset(train_full, train_idx)
val_ds = torch.utils.data.Subset(val_full, val_idx)
test_ds = torch.utils.data.Subset(val_full, test_idx)

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=CFG["num_workers"])
val_loader = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"])
test_loader = DataLoader(test_ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"])

print(f"\nTrain: {len(train_ds)} patches")
print(f"Val:   {len(val_ds)} patches")
print(f"Test:  {len(test_ds)} patches")

# ============================================================
# MODÈLE
# ============================================================
print("\n" + "=" * 60)
print("CONSTRUCTION DU MODÈLE")
print("=" * 60)

model = build_segformer_22ch().cuda()
criterion = DiceFocalLoss(alpha=0.7, gamma=2.0)
optimizer = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

# OneCycleLR
scheduler = OneCycleLR(
    optimizer,
    max_lr=CFG["lr"] * 10,
    epochs=CFG["epochs"],
    steps_per_epoch=len(train_loader),
    pct_start=0.3,
    div_factor=25,
    final_div_factor=1000
)

print(f"Paramètres: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# ============================================================
# ENTRAÎNEMENT
# ============================================================
print("\n" + "=" * 60)
print("ENTRAÎNEMENT")
print("=" * 60)

best_val_iou = 0.0
patience_count = 0
os.makedirs("outputs", exist_ok=True)

print(f"\n{'Ep':>3} | {'Train Loss':>10} | {'Val Loss':>9} | {'Val IoU':>7} | {'Val F1':>6} | {'Val Prec':>7} | {'Val Rec':>7} | {'Time':>6}")
print("-" * 85)

for epoch in range(1, CFG["epochs"] + 1):
    t0 = time.time()
    
    # ===== TRAIN =====
    model.train()
    train_losses = []
    
    for imgs, labels in train_loader:
        imgs = imgs.cuda()
        labels = labels.cuda()
        
        optimizer.zero_grad()
        logits = model(pixel_values=imgs).logits
        loss = criterion(logits, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        train_losses.append(loss.item())
    
    # ===== VALIDATION =====
    model.eval()
    val_losses = []
    val_ious = []
    val_f1s = []
    val_precs = []
    val_recs = []
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.cuda()
            labels = labels.cuda()
            
            logits = model(pixel_values=imgs).logits
            loss = criterion(logits, labels)
            val_losses.append(loss.item())
            
            iou, f1, prec, rec = compute_metrics(logits, labels)
            val_ious.append(iou)
            val_f1s.append(f1)
            val_precs.append(prec)
            val_recs.append(rec)
    
    tr_loss = np.mean(train_losses)
    val_loss = np.mean(val_losses)
    val_iou = np.mean(val_ious)
    val_f1 = np.mean(val_f1s)
    val_prec = np.mean(val_precs)
    val_rec = np.mean(val_recs)
    elapsed = time.time() - t0
    
    print(f"{epoch:>3} | {tr_loss:>10.4f} | {val_loss:>9.4f} | {val_iou:>7.3f} | {val_f1:>6.3f} | {val_prec:>7.3f} | {val_rec:>7.3f} | {elapsed:>5.1f}s")
    
    if val_iou > best_val_iou:
        best_val_iou = val_iou
        torch.save(model.state_dict(), "outputs/best_model_optimized.pt")
        print(f"    *** MEILLEUR MODÈLE — IoU={val_iou:.3f} ***")
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= CFG["patience"]:
            print(f"\n⚠️ Early stopping à l'époque {epoch}")
            break

# ============================================================
# TEST FINAL
# ============================================================
print("\n" + "=" * 60)
print("ÉVALUATION SUR LE TEST SET")
print("=" * 60)

model.load_state_dict(torch.load("outputs/best_model_optimized.pt"))
model.eval()

all_tp = all_fp = all_fn = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.cuda()
        labels = labels.cuda()
        
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(128, 128), mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        
        all_tp += ((preds == 1) & (labels == 1)).sum().item()
        all_fp += ((preds == 1) & (labels == 0)).sum().item()
        all_fn += ((preds == 0) & (labels == 1)).sum().item()

test_iou = all_tp / (all_tp + all_fp + all_fn + 1e-6)
test_f1 = 2 * all_tp / (2 * all_tp + all_fp + all_fn + 1e-6)
test_prec = all_tp / (all_tp + all_fp + 1e-6)
test_rec = all_tp / (all_tp + all_fn + 1e-6)

print("\n" + "=" * 50)
print("   RÉSULTATS FINAUX — Landslide S12 Optimisé")
print("=" * 50)
print(f"   IoU       : {test_iou:.4f}  ({test_iou*100:.1f}%)")
print(f"   F1        : {test_f1:.4f}  ({test_f1*100:.1f}%)")
print(f"   Precision : {test_prec:.4f}")
print(f"   Recall    : {test_rec:.4f}")
print("=" * 50)

results = {
    "model": "SegFormer-B2",
    "modality": "S12Landslides-22ch-optimized",
    "augmentations": True,
    "normalization": "per_channel",
    "test_iou": round(test_iou, 4),
    "test_f1": round(test_f1, 4),
    "test_precision": round(test_prec, 4),
    "test_recall": round(test_rec, 4),
    "best_val_iou": round(best_val_iou, 4),
}

with open("outputs/results_optimized.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Résultats sauvegardés dans outputs/results_optimized.json")