"""
Entraînement mixte: Landslide4Sense (images PNG) + Bologhine
Adapté à ta structure de dossiers
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import sys
import os
from PIL import Image
import glob
from tqdm import tqdm

sys.path.insert(0, '.')
from src.models.segformer_22ch import build_segformer_22ch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Device: {DEVICE}")

# ============================================================
# Dataset Landslide4Sense (format images PNG)
# ============================================================
class L4SImageDataset(Dataset):
    def __init__(self, root_dir="data/landslide4sense", split="train", target_size=(128, 128)):
        """
        root_dir: data/landslide4sense/
        split: 'train', 'validation', 'test'
        """
        self.target_size = target_size
        self.images = []
        self.masks = []
        
        # Chemins
        img_dir = os.path.join(root_dir, "images", split)
        mask_dir = os.path.join(root_dir, "annotations", split)
        
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"❌ {img_dir} not found")
        
        # Récupérer toutes les images
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")) + 
                          glob.glob(os.path.join(img_dir, "*.tif")))
        
        print(f"📂 Chargement L4S {split}...")
        for img_path in tqdm(img_files, desc=f"L4S {split}"):
            # Nom du fichier sans extension
            basename = os.path.splitext(os.path.basename(img_path))[0]
            
            # Chercher le masque correspondant
            mask_path = os.path.join(mask_dir, f"{basename}.png")
            if not os.path.exists(mask_path):
                mask_path = os.path.join(mask_dir, f"{basename}.tif")
            
            if not os.path.exists(mask_path):
                continue
            
            # Charger image et masque
            img = np.array(Image.open(img_path)).astype(np.float32)
            mask = np.array(Image.open(mask_path))
            
            # Normaliser l'image (0-1)
            if img.max() > 1:
                img = img / 255.0
            
            # Convertir masque en binaire (landslide=1, background=0)
            mask = (mask > 0).astype(np.int64)
            
            # Redimensionner si nécessaire
            if img.shape[0] != target_size[0] or img.shape[1] != target_size[1]:
                from scipy.ndimage import zoom
                scale_h = target_size[0] / img.shape[0]
                scale_w = target_size[1] / img.shape[1]
                
                # Image: interpolation bilinéaire
                if len(img.shape) == 3:
                    img = zoom(img, (scale_h, scale_w, 1), order=1)
                else:
                    img = zoom(img, (scale_h, scale_w), order=1)
                
                # Masque: interpolation nearest
                mask = zoom(mask, (scale_h, scale_w), order=0)
            
            # S'assurer que l'image a 14 canaux (L4S)
            if len(img.shape) == 2:
                img = np.stack([img] * 14, axis=0)
            elif img.shape[2] == 3:
                # Convertir RGB → 14 canaux (répéter)
                img = np.repeat(img[:, :, 0:1], 14, axis=2)
                img = np.transpose(img, (2, 0, 1))
            elif img.shape[2] > 14:
                img = np.transpose(img[:, :, :14], (2, 0, 1))
            else:
                img = np.transpose(img, (2, 0, 1))
            
            # Convertir L4S (14 canaux) → MHIA-VLM (22 canaux)
            img_22ch = l4s_to_mhia_22ch(img)
            
            self.images.append(img_22ch.astype(np.float32))
            self.masks.append(mask.astype(np.int64))
        
        print(f"✅ L4S {split}: {len(self.images)} images chargées")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), torch.from_numpy(self.masks[idx])


# ============================================================
# Dataset Bologhine (patches Novembre)
# ============================================================
class BologhinePatchDataset(Dataset):
    def __init__(self, patches_path, coords_path, mask_path, 
                 pos_ratio=1.0, neg_samples=500, augment=True):
        """
        patches_path: data/nov_patches/nov_patches.npy
        coords_path: data/nov_patches/nov_coords.npy
        mask_path: data/bologhine_mask.npy
        """
        self.patches = np.load(patches_path)
        self.coords = np.load(coords_path)
        self.mask_global = np.load(mask_path)
        self.augment = augment
        
        # Séparer patches positifs et négatifs
        pos_indices = []
        neg_indices = []
        
        for idx, (r, c) in enumerate(self.coords):
            patch_mask = self.mask_global[r:r+128, c:c+128]
            if patch_mask.sum() > 0:
                pos_indices.append(idx)
            else:
                neg_indices.append(idx)
        
        # Échantillonnage équilibré
        n_pos = int(len(pos_indices) * pos_ratio)
        n_neg = min(neg_samples, len(neg_indices))
        
        np.random.seed(42)
        self.indices = (np.random.choice(pos_indices, n_pos, replace=False).tolist() + 
                        np.random.choice(neg_indices, n_neg, replace=False).tolist())
        
        print(f"📂 Bologhine Dataset")
        print(f"   - Positifs: {n_pos} (sur {len(pos_indices)})")
        print(f"   - Négatifs: {n_neg} (sur {len(neg_indices)})")
        print(f"   - Total: {len(self.indices)}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        patch = self.patches[real_idx].copy()
        r, c = self.coords[real_idx]
        mask_patch = self.mask_global[r:r+128, c:c+128].copy()
        
        # Augmentation de données
        if self.augment and np.random.random() < 0.5:
            # Rotation aléatoire
            k = np.random.randint(1, 4)
            patch = np.rot90(patch, k, axes=(1, 2))
            mask_patch = np.rot90(mask_patch, k)
        
        if self.augment and np.random.random() < 0.3:
            # Flip horizontal
            patch = np.flip(patch, axis=2)
            mask_patch = np.flip(mask_patch, axis=1)
        
        return torch.from_numpy(patch).float(), torch.from_numpy(mask_patch).long()


# ============================================================
# Conversion L4S → 22 canaux MHIA-VLM
# ============================================================
def l4s_to_mhia_22ch(l4s_img):
    """
    Convertit L4S (14 canaux) vers MHIA-VLM 22 canaux
    """
    H, W = l4s_img.shape[1], l4s_img.shape[2]
    out = np.zeros((22, H, W), dtype=np.float32)
    
    # Optique S2 (canaux 5-10): B2,B3,B4,B8,B11,B12
    out[5] = l4s_img[1]   # B2
    out[6] = l4s_img[2]   # B3
    out[7] = l4s_img[3]   # B4
    out[8] = l4s_img[7]   # B8
    out[9] = l4s_img[10]  # B11
    out[10] = l4s_img[11] # B12
    
    # Indices spectraux (canaux 11-14)
    b2, b3, b4, b8 = out[5], out[6], out[7], out[8]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    mndwi = (b3 - b4) / (b3 + b4 + 1e-6)
    bsi = ((b8 + b4) - (b3 + b2)) / ((b8 + b4) + (b3 + b2) + 1e-6)
    
    out[11] = ndvi
    out[12] = ndwi
    out[13] = mndwi
    out[14] = bsi
    
    # Terrain (canaux 18-21)
    out[18] = l4s_img[12]  # slope
    # TWI approximatif
    slope_safe = np.clip(l4s_img[12], 0.1, 90)
    out[19] = np.log(100 / (slope_safe + 1))
    out[20] = 0  # flow accumulation
    out[21] = 0  # curvature
    
    # Normalisation par canal
    for c in range(22):
        mu, std = out[c].mean(), out[c].std()
        if std > 1e-6:
            out[c] = np.clip((out[c] - mu) / std, -5, 5)
        else:
            out[c] = 0
    
    return out


# ============================================================
# Entraînement mixte
# ============================================================
def train_mixed_model(epochs=15, batch_size=4, lr=1e-5):
    print("=" * 60)
    print("ENTRAÎNEMENT MIXTE - L4S + BOLOGHINE")
    print("=" * 60)
    
    # Charger datasets
    print("\n📁 Chargement des données...")
    l4s_train = L4SImageDataset(split="train")
    l4s_val = L4SImageDataset(split="validation")
    
    bolo_dataset = BologhinePatchDataset(
        patches_path="data/nov_patches/nov_patches.npy",
        coords_path="data/nov_patches/nov_coords.npy",
        mask_path="data/bologhine_mask.npy",
        pos_ratio=0.8,
        neg_samples=400
    )
    
    # Mélanger les datasets
    train_dataset = ConcatDataset([l4s_train, bolo_dataset])
    
    # Pondération des classes (landslide x20)
    class_weight = torch.tensor([1.0, 20.0]).to(DEVICE)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(l4s_val, batch_size=batch_size, 
                            shuffle=False, num_workers=0)
    
    print(f"\n📊 Statistiques d'entraînement:")
    print(f"   - Train L4S: {len(l4s_train)} images")
    print(f"   - Train Bologhine: {len(bolo_dataset)} patches")
    print(f"   - Validation L4S: {len(l4s_val)} images")
    print(f"   - Class weight landslide: {class_weight[1].item():.1f}")
    
    # Modèle
    model = build_segformer_22ch().to(DEVICE)
    
    # Charger pré-entraînement si disponible
    pretrained = "checkpoints/best_segformer_l4s_22ch.pt"
    if os.path.exists(pretrained):
        model.load_state_dict(torch.load(pretrained, map_location=DEVICE))
        print(f"✅ Chargé pré-entraînement: {pretrained}")
    else:
        print("⚠️ Pas de pré-entraînement, départ from scratch")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                      factor=0.5, patience=3)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    
    # Boucle d'entraînement
    best_val_loss = float('inf')
    best_iou = 0
    
    for epoch in range(epochs):
        # Entraînement
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for imgs, masks in train_bar:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(imgs).logits
            logits = nn.functional.interpolate(logits, size=(128, 128), 
                                                mode='bilinear', align_corners=False)
            
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        val_ious = []
        
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                logits = model(imgs).logits
                logits = nn.functional.interpolate(logits, size=(128, 128),
                                                    mode='bilinear', align_corners=False)
                
                loss = criterion(logits, masks)
                val_loss += loss.item()
                
                # IoU
                preds = torch.argmax(logits, dim=1)
                intersection = ((preds == 1) & (masks == 1)).sum().float()
                union = ((preds == 1) | (masks == 1)).sum().float()
                iou = (intersection / (union + 1e-6)).item()
                val_ious.append(iou)
        
        avg_val_loss = val_loss / len(val_loader)
        avg_iou = np.mean(val_ious)
        
        scheduler.step(avg_val_loss)
        
        print(f"\n📈 Epoch {epoch+1}/{epochs}")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Val Loss:   {avg_val_loss:.4f}")
        print(f"   Val IoU:    {avg_iou:.4f}")
        print(f"   LR:         {optimizer.param_groups[0]['lr']:.2e}")
        
        # Sauvegarde
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_iou = avg_iou
            torch.save(model.state_dict(), "checkpoints/landslide_mixed_best.pt")
            print(f"   ✅ Meilleur modèle sauvegardé (IoU={avg_iou:.4f})")
        
        print("-" * 40)
    
    print("\n✅ Entraînement terminé!")
    print(f"   Modèle: checkpoints/landslide_mixed_best.pt")
    print(f"   Best Val Loss: {best_val_loss:.4f}")
    print(f"   Best IoU: {best_iou:.4f}")
    
    return model


# ============================================================
# Test sur Bologhine
# ============================================================
def test_on_bologhine():
    print("\n" + "=" * 60)
    print("TEST SUR BOLOGHINE")
    print("=" * 60)
    
    model = build_segformer_22ch().to(DEVICE)
    model.load_state_dict(torch.load("checkpoints/landslide_mixed_best.pt", 
                                      map_location=DEVICE))
    model.eval()
    
    patches = np.load("data/nov_patches/nov_patches.npy")
    coords = np.load("data/nov_patches/nov_coords.npy")
    H, W = 4442, 3583
    
    prob = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    
    with torch.no_grad():
        for i in range(0, len(patches), 8):
            x = torch.from_numpy(patches[i:i+8]).float().to(DEVICE)
            logits = model(x).logits
            logits = nn.functional.interpolate(logits, size=(128, 128),
                                                mode='bilinear', align_corners=False)
            pr = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            
            for j, (r, c) in enumerate(coords[i:i+8]):
                prob[r:r+128, c:c+128] += pr[j]
                count[r:r+128, c:c+128] += 1
    
    count = np.where(count == 0, 1, count)
    prob = prob / count
    
    print("\n📊 Résultats sur Bologhine:")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        px = (prob > t).sum()
        print(f"   Seuil {t}: {px:,} px ({px/prob.size*100:.4f}%)")
    
    bolo_mask = prob > 0.5
    bolo_px = bolo_mask[3050:3250, 650:850].sum()
    print(f"\n   Zone Bologhine (r:3050-3250, c:650-850): {bolo_px:,} px")
    print(f"   Probabilité max: {prob.max():.4f}")
    
    return prob


if __name__ == "__main__":
    model = train_mixed_model(epochs=15, batch_size=4, lr=1e-5)
    prob_map = test_on_bologhine()
    
    print("\n" + "=" * 60)
    print("✅ MODÈLE PRÊT - checkpoints/landslide_mixed_best.pt")
    print("=" * 60)