"""
Fine-tuning direct du modèle SegFormer sur les patches Bologhine
Utilise le modèle pré-entraîné best_segformer_l4s_22ch.pt comme point de départ
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Dataset
import sys
import os
from tqdm import tqdm

sys.path.insert(0, '.')
from src.models.segformer_22ch import build_segformer_22ch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Device: {DEVICE}")

# ============================================================
# Dataset Bologhine
# ============================================================
class BologhineDataset(Dataset):
    def __init__(self, patches_path, coords_path, mask_path, augment=True):
        print("📂 Chargement des patches Bologhine...")
        self.patches = np.load(patches_path)
        self.coords = np.load(coords_path)
        self.mask_global = np.load(mask_path)
        self.augment = augment
        
        # Compter les patches positifs/négatifs
        pos_indices = []
        neg_indices = []
        
        for idx, (r, c) in enumerate(self.coords):
            patch_mask = self.mask_global[r:r+128, c:c+128]
            if patch_mask.sum() > 0:
                pos_indices.append(idx)
            else:
                neg_indices.append(idx)
        
        # Équilibrage: tous les positifs + échantillon de négatifs
        n_pos = len(pos_indices)
        n_neg = min(n_pos * 3, len(neg_indices))  # 3x plus de négatifs
        
        np.random.seed(42)
        self.indices = pos_indices + np.random.choice(neg_indices, n_neg, replace=False).tolist()
        
        print(f"📊 Bologhine Dataset:")
        print(f"   - Patches positifs: {n_pos}")
        print(f"   - Patches négatifs: {n_neg}")
        print(f"   - Total: {len(self.indices)}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        patch = self.patches[real_idx].copy()  # Copie pour éviter les problèmes de stride
        r, c = self.coords[real_idx]
        mask_patch = self.mask_global[r:r+128, c:c+128].copy()
        
        # Augmentation (copie explicite pour éviter les strides négatifs)
        if self.augment:
            if np.random.random() < 0.5:
                k = np.random.randint(1, 4)
                patch = np.rot90(patch, k, axes=(1, 2)).copy()
                mask_patch = np.rot90(mask_patch, k).copy()
            
            if np.random.random() < 0.3:
                patch = np.flip(patch, axis=2).copy()
                mask_patch = np.flip(mask_patch, axis=1).copy()
        
        return torch.from_numpy(patch).float(), torch.from_numpy(mask_patch).long()


# ============================================================
# Validation sur Bologhine
# ============================================================
def validate_on_bologhine(model, dataset, batch_size=4):
    """Validation rapide sur quelques patches"""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_iou = 0
    total_pixels = 0
    
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc="Validation"):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits = model(imgs).logits
            logits = nn.functional.interpolate(logits, size=(128, 128),
                                                mode='bilinear', align_corners=False)
            
            preds = torch.argmax(logits, dim=1)
            
            # IoU pour landslide (classe 1)
            intersection = ((preds == 1) & (masks == 1)).sum().float()
            union = ((preds == 1) | (masks == 1)).sum().float()
            iou = (intersection / (union + 1e-6)).mean().item()
            total_iou += iou * len(imgs)
            total_pixels += len(imgs)
    
    return total_iou / total_pixels


# ============================================================
# Entraînement
# ============================================================
def train_bologhine(epochs=30, batch_size=4, lr=1e-5):
    print("=" * 60)
    print("FINE-TUNING SUR BOLOGHINE")
    print("=" * 60)
    
    # Charger le modèle pré-entraîné
    model = build_segformer_22ch().to(DEVICE)
    pretrained_path = "checkpoints/best_segformer_l4s_22ch.pt"
    
    if os.path.exists(pretrained_path):
        model.load_state_dict(torch.load(pretrained_path, map_location=DEVICE))
        print(f"✅ Chargé pré-entraînement: {pretrained_path}")
    else:
        print(f"⚠️ Pré-entraînement non trouvé: {pretrained_path}")
        print("   Départ from scratch...")
    
    # Dataset
    dataset = BologhineDataset(
        patches_path="data/nov_patches/nov_patches.npy",
        coords_path="data/nov_patches/nov_coords.npy",
        mask_path="data/bologhine_mask.npy",
        augment=True
    )
    
    # Split train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Pondération des classes (landslide = 15x plus important)
    class_weight = torch.tensor([1.0, 15.0]).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', 
                                                      factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    
    print(f"\n📊 Statistiques:")
    print(f"   - Train patches: {train_size}")
    print(f"   - Val patches: {val_size}")
    print(f"   - Class weight landslide: {class_weight[1].item():.1f}")
    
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
        
        # Validation IoU
        val_iou = validate_on_bologhine(model, val_dataset, batch_size)
        
        scheduler.step(val_iou)
        
        print(f"\n📈 Epoch {epoch+1}/{epochs}")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Val IoU:    {val_iou:.4f}")
        print(f"   LR:         {optimizer.param_groups[0]['lr']:.2e}")
        
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "checkpoints/landslide_bologhine_finetuned.pt")
            print(f"   ✅ Meilleur modèle sauvegardé (IoU={val_iou:.4f})")
        
        print("-" * 40)
    
    print("\n✅ Fine-tuning terminé!")
    print(f"   Modèle: checkpoints/landslide_bologhine_finetuned.pt")
    print(f"   Best Val IoU: {best_iou:.4f}")
    
    return model


# ============================================================
# Test complet sur Bologhine
# ============================================================
def test_full_bologhine():
    print("\n" + "=" * 60)
    print("TEST COMPLET SUR BOLOGHINE")
    print("=" * 60)
    
    # Charger le modèle fine-tuné
    model = build_segformer_22ch().to(DEVICE)
    model_path = "checkpoints/landslide_bologhine_finetuned.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Modèle non trouvé: {model_path}")
        print("   Lancez d'abord l'entraînement")
        return None
    
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    
    # Charger tous les patches
    patches = np.load("data/nov_patches/nov_patches.npy")
    coords = np.load("data/nov_patches/nov_coords.npy")
    H, W = 4442, 3583
    mask_global = np.load("data/bologhine_mask.npy")
    
    # Inférence complète
    prob = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    
    print("🔄 Inférence sur tous les patches...")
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
    
    print("\n📊 Résultats sur l'ensemble de la zone:")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        px = (prob > t).sum()
        print(f"   Seuil {t}: {px:,} px ({px/prob.size*100:.4f}%)")
    
    # Zone spécifique Bologhine
    bolo_mask = prob > 0.5
    bolo_px = bolo_mask[3050:3250, 650:850].sum()
    truth_px = mask_global[3050:3250, 650:850].sum()
    
    print(f"\n📍 Zone Bologhine (r:3050-3250, c:650-850):")
    print(f"   - Pixels détectés (>0.5): {bolo_px:,}")
    print(f"   - Pixels vérité terrain: {truth_px:,}")
    print(f"   - Probabilité max: {prob.max():.4f}")
    
    # Sauvegarde de la carte
    np.save("outputs/bologhine_prob_map.npy", prob)
    print("\n✅ Carte sauvegardée: outputs/bologhine_prob_map.npy")
    
    return prob


if __name__ == "__main__":
    # Étape 1: Fine-tuning
    print("\n🚀 DÉBUT DU FINE-TUNING SUR BOLOGHINE")
    print("   (30 époques, environ 15-20 minutes sur GPU)")
    model = train_bologhine(epochs=30, batch_size=4, lr=1e-5)
    
    # Étape 2: Test complet
    prob_map = test_full_bologhine()
    
    print("\n" + "=" * 60)
    print("✅ MODÈLE PRÊT - checkpoints/landslide_bologhine_finetuned.pt")
    print("=" * 60)