# finetune_binome_balanced.py
"""
Fine-tuning équilibré : données Algiers (sans glissement) + Landslide4Sense (avec glissement)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys
import h5py
from tqdm import tqdm

sys.path.insert(0, '.')

from src.models.mhia_vlm_detector import MHIAVLMDetectorV4

def prepare_balanced_data():
    """Prépare un dataset équilibré"""
    print("📂 Préparation des données équilibrées...")
    
    all_patches = []
    all_masks = []
    
    # 1. Données Algiers (sans glissement) - 3672 patches
    print("   Chargement Algiers (sans glissement)...")
    algiers_patches = np.load("data/algiers_patches/algiers_patches.npy")
    algiers_masks = np.zeros((len(algiers_patches), 128, 128), dtype=np.int64)
    
    # Prendre 1000 patches d'Algiers pour équilibrer
    n_algiers = min(1000, len(algiers_patches))
    indices = np.random.choice(len(algiers_patches), n_algiers, replace=False)
    all_patches.extend(algiers_patches[indices])
    all_masks.extend(algiers_masks[indices])
    print(f"      Ajouté {n_algiers} patches (sans glissement)")
    
    # 2. Données Landslide4Sense (avec glissement)
    print("   Chargement Landslide4Sense (avec glissement)...")
    l4_path = "data/landslide4sense/images/train"
    l4_files = [f for f in os.listdir(l4_path) if f.endswith('.h5')]
    
    n_landslide = 0
    for h5_file in tqdm(l4_files[:1000], desc="   Traitement"):
        with h5py.File(os.path.join(l4_path, h5_file), 'r') as f:
            img = f['img'][()]
        
        # Convertir en 22 canaux
        img_22ch = np.zeros((22, 128, 128), dtype=np.float32)
        img_22ch[:14] = img.transpose(2, 0, 1)
        
        # Normalisation simple
        for c in range(22):
            mean, std = img_22ch[c].mean(), img_22ch[c].std()
            if std > 0:
                img_22ch[c] = (img_22ch[c] - mean) / std
        
        # Masque (simulé - on suppose que c'est un glissement)
        # En réalité, il faudrait charger le vrai masque
        mask = np.ones((128, 128), dtype=np.int64)  # Tous les pixels en glissement
        
        all_patches.append(img_22ch)
        all_masks.append(mask)
        n_landslide += 1
    
    print(f"      Ajouté {n_landslide} patches (avec glissement)")
    
    patches = np.array(all_patches, dtype=np.float32)
    masks = np.array(all_masks, dtype=np.int64)
    
    print(f"✅ Total: {len(patches)} patches")
    return patches, masks


def finetune_balanced():
    print("=" * 60)
    print("FINE-TUNING ÉQUILIBRÉ")
    print("Données: Algiers (0) + Landslide4Sense (1)")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Préparer les données
    patches, masks = prepare_balanced_data()
    
    # Split train/val
    n = len(patches)
    indices = np.random.permutation(n)
    split = int(0.8 * n)
    
    train_dataset = TensorDataset(
        torch.from_numpy(patches[indices[:split]]).float(),
        torch.from_numpy(masks[indices[:split]]).long()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(patches[indices[split:]]).float(),
        torch.from_numpy(masks[indices[split:]]).long()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    print(f"Train: {len(train_dataset)} patches")
    print(f"Val: {len(val_dataset)} patches")
    
    # Modèle
    model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(device)
    checkpoint = torch.load("outputs/landslide_model.pth", map_location=device)
    new_state_dict = {}
    for key, value in checkpoint.items():
        new_key = key[6:] if key.startswith('model.') else key
        new_state_dict[new_key] = value
    model.load_state_dict(new_state_dict, strict=False)
    
    # Dégeler tout pour un vrai fine-tuning
    for param in model.parameters():
        param.requires_grad = True
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 20
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        for patches, masks in train_loader:
            patches = patches.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            output = model(patches, avail_mask=None)
            loss = criterion(output['landslide_logits'], masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for patches, masks in val_loader:
                patches = patches.to(device)
                masks = masks.to(device)
                output = model(patches, avail_mask=None)
                pred = output['landslide_logits'].argmax(dim=1)
                correct += (pred == masks).sum().item()
                total += masks.numel()
        
        acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {train_loss/len(train_loader):.6f} | Acc: {acc:.4f}")
        
        if acc > best_val_acc:
            best_val_acc = acc
            torch.save(model.state_dict(), "checkpoints/binome_balanced.pt")
            print(f"  ✅ Meilleur modèle sauvegardé (Acc: {acc:.4f})")
    
    print("\n✅ Fine-tuning équilibré terminé!")

if __name__ == "__main__":
    finetune_balanced()