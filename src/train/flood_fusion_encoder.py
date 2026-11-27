"""
Entraînement du Fusion Encoder avec découpage en patches
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import numpy as np

sys.path.insert(0, '.')

from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.flood_fusion_encoder import FloodModelWithSegformer

def extract_patches(img, mask, patch_size=128):
    """Découpe une image 512x512 en patches 128x128"""
    patches_img = []
    patches_mask = []
    h, w = img.shape[1], img.shape[2]
    
    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            patch_img = img[:, i:i+patch_size, j:j+patch_size]
            patch_mask = mask[i:i+patch_size, j:j+patch_size]
            patches_img.append(patch_img)
            patches_mask.append(patch_mask)
    
    return patches_img, patches_mask

class PatchedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, patch_size=128):
        self.patches = []
        self.masks = []
        
        print(f"   Découpage du dataset en patches {patch_size}x{patch_size}...")
        for i in range(len(dataset)):
            img, mask = dataset[i]
            patches_img, patches_mask = extract_patches(img, mask, patch_size)
            self.patches.extend(patches_img)
            self.masks.extend(patches_mask)
        
        print(f"   {len(self.patches)} patches créés")
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        return self.patches[idx], self.masks[idx]

def train_with_patches():
    print("=" * 60)
    print("ENTRAÎNEMENT FUSION ENCODER - AVEC PATCHES")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Datasets complets
    print("\n📂 Chargement des datasets...")
    train_ds = Sen1Floods11FullDataset("train")
    val_ds = Sen1Floods11FullDataset("val")
    
    # Découpage en patches 128x128
    print("\n🔄 Découpage en patches...")
    train_patched = PatchedDataset(train_ds, patch_size=128)
    val_patched = PatchedDataset(val_ds, patch_size=128)
    
    # 16 patches par image (512/128 = 4x4 = 16)
    print(f"\n📊 Statistiques:")
    print(f"   Train: {len(train_ds)} images → {len(train_patched)} patches")
    print(f"   Val: {len(val_ds)} images → {len(val_patched)} patches")
    
    train_loader = DataLoader(train_patched, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_patched, batch_size=8, shuffle=False, num_workers=0)
    
    # Modèle
    model = FloodModelWithSegformer().to(device)
    
    # Paramètres entraînables
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"\n📊 Paramètres entraînables: {sum(p.numel() for p in trainable_params):,}")
    
    optimizer = optim.AdamW(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 50
    best_iou = 0.0
    
    print(f"\n🏃 Entraînement pour {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for img, mask in train_loader:
            img = img.to(device)
            mask = mask.to(device)
            
            sar = img[:, :5, :, :]
            optical = img[:, 5:18, :, :]
            
            output = model(sar, optical)
            loss = criterion(output, mask)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        
        with torch.no_grad():
            for img, mask in val_loader:
                img = img.to(device)
                mask = mask.to(device)
                
                sar = img[:, :5, :, :]
                optical = img[:, 5:18, :, :]
                
                output = model(sar, optical)
                loss = criterion(output, mask)
                val_loss += loss.item()
                
                pred = output.argmax(dim=1)
                intersection = ((pred == mask) & (mask > 0)).sum().float()
                union = ((pred > 0) | (mask > 0)).sum().float()
                iou = (intersection / (union + 1e-6)).item()
                val_iou += iou
        
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({
                'sar_encoder': model.sar_encoder.state_dict(),
                'optical_encoder': model.optical_encoder.state_dict(),
                'cross_attn': model.cross_attn.state_dict(),
                'projection': model.projection.state_dict(),
            }, "checkpoints/flood_encoder_patched.pt")
            print(f"  ✅ Meilleur modèle sauvegardé (IoU: {val_iou:.4f})")
    
    print("\n" + "=" * 60)
    print(f"✅ Entraînement terminé!")
    print(f"   Meilleur IoU: {best_iou:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    train_with_patches()