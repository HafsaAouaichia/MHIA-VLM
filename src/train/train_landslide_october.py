"""
Entraînement avec données Octobre comme négatifs
Apprend à différencier inondation vs glissement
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

class MixedLandslideDataset(Dataset):
    def __init__(self):
        self.patches = []
        self.masks = []
        
        # 1. Patches Bologhine (positifs)
        print("📂 Chargement patches Bologhine...")
        bolo_patches = np.load('data/nov_patches/nov_patches.npy')
        bolo_coords = np.load('data/nov_patches/nov_coords.npy')
        bolo_mask = np.load('data/bologhine_mask.npy')
        
        for idx, (r, c) in enumerate(bolo_coords):
            patch_mask = bolo_mask[r:r+128, c:c+128]
            if patch_mask.sum() > 0:  # patch avec glissement
                self.patches.append(bolo_patches[idx])
                self.masks.append(patch_mask)
        
        print(f"   Patches positifs (Bologhine): {len(self.patches)}")
        
        # 2. Patches Octobre (négatifs - pas de glissement)
        print("📂 Chargement patches Octobre comme négatifs...")
        oct_patches = np.load('data/algiers_patches/algiers_patches.npy')
        oct_coords = np.load('data/algiers_patches/algiers_coords.npy')
        oct_negative_mask = np.load('data/october_non_landslide_mask.npy')
        
        neg_count = 0
        for idx, (r, c) in enumerate(oct_coords[:500]):  # échantillon
            # Zone inondée = pas glissement
            if oct_negative_mask[r:r+128, c:c+128].sum() > 0:
                self.patches.append(oct_patches[idx])
                self.masks.append(np.zeros((128, 128), dtype=np.uint8))
                neg_count += 1
        
        print(f"   Patches négatifs (Octobre inondation): {neg_count}")
        print(f"   Total: {len(self.patches)}")
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.patches[idx]).float(), torch.from_numpy(self.masks[idx]).long()

def train():
    dataset = MixedLandslideDataset()
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    model = build_segformer_22ch().to(DEVICE)
    
    # Charger le modèle fine-tuné existant
    model.load_state_dict(torch.load('checkpoints/landslide_bologhine_finetuned.pt', map_location=DEVICE))
    print("✅ Chargé modèle existant")
    
    # Pondération: landslide x20
    class_weight = torch.tensor([1.0, 20.0]).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weight)
    
    model.train()
    for epoch in range(10):
        total_loss = 0
        for imgs, masks in tqdm(loader, desc=f"Epoch {epoch+1}/10"):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(imgs).logits
            logits = nn.functional.interpolate(logits, size=(128, 128), mode='bilinear')
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(loader):.4f}")
    
    torch.save(model.state_dict(), "checkpoints/landslide_october_finetuned.pt")
    print("✅ Modèle sauvegardé: checkpoints/landslide_october_finetuned.pt")

if __name__ == "__main__":
    train()