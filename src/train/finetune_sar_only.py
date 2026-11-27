"""
Fine-tuning du SegFormer pour le mode SAR-Only
Entraîne le modèle avec dropout des canaux optiques
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os
import random

sys.path.insert(0, '.')

from src.models.segformer_22ch import build_segformer_22ch

def finetune_sar_only():
    print("=" * 60)
    print("FINE-TUNING POUR MODE SAR-ONLY")
    print("Dropout aléatoire des canaux optiques pendant l'entraînement")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Charger les données (utilisez vos patches)
    print("\n📂 Chargement des données...")
    
    # Si vous avez les données préparées avec dataset_flood_full
    from src.data.dataset_flood_full import Sen1Floods11FullDataset
    from torch.utils.data import DataLoader
    
    train_ds = Sen1Floods11FullDataset("train")
    val_ds = Sen1Floods11FullDataset("val")
    
    # Fonction pour découper en patches
    def extract_patches(img, mask, patch_size=128):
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
    
    # Appliquer le découpage
    train_patches = []
    train_masks = []
    val_patches = []
    val_masks = []
    
    print("🔄 Découpage des images en patches...")
    for i in range(len(train_ds)):
        img, mask = train_ds[i]
        patches, masks = extract_patches(img, mask)
        train_patches.extend(patches)
        train_masks.extend(masks)
    
    for i in range(len(val_ds)):
        img, mask = val_ds[i]
        patches, masks = extract_patches(img, mask)
        val_patches.extend(patches)
        val_masks.extend(masks)
    
    train_patches = torch.stack(train_patches).numpy()
    train_masks = torch.stack(train_masks).numpy()
    val_patches = torch.stack(val_patches).numpy()
    val_masks = torch.stack(val_masks).numpy()
    
    print(f"Train: {len(train_patches)} patches")
    print(f"Val: {len(val_patches)} patches")
    
    # Datasets
    train_dataset = TensorDataset(
        torch.from_numpy(train_patches).float(),
        torch.from_numpy(train_masks).long()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(val_patches).float(),
        torch.from_numpy(val_masks).long()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Charger votre modèle pré-entraîné
    print("\n📦 Chargement du modèle SegFormer pré-entraîné...")
    model = build_segformer_22ch().to(device)
    checkpoint = torch.load("outputs/best_segformer_flood_full.pt", map_location=device)
    
    # Adapter pour 2 classes
    if 'decode_head.classifier.weight' in checkpoint:
        if checkpoint['decode_head.classifier.weight'].shape[0] != 2:
            checkpoint['decode_head.classifier.weight'] = checkpoint['decode_head.classifier.weight'][:2]
            checkpoint['decode_head.classifier.bias'] = checkpoint['decode_head.classifier.bias'][:2]
    model.load_state_dict(checkpoint, strict=False)
    print("✅ Modèle chargé")
    
    # 🔑 Geler les premières couches (optionnel)
    # Pour un fine-tuning plus rapide, on gèle les premières couches
    for name, param in model.named_parameters():
        if 'encoder' in name and 'layer' in name:
            # Geler les 2 premières couches de l'encodeur
            if 'layer1' in name or 'layer2' in name:
                param.requires_grad = False
    
    # Vérifier les paramètres entraînables
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"\n📊 Paramètres entraînables: {sum(p.numel() for p in trainable_params):,}")
    
    # Optimiseur avec learning rate plus faible pour fine-tuning
    optimizer = optim.AdamW(trainable_params, lr=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 30
    best_iou = 0.0
    sar_only_prob = 0.3  # 30% des patches en mode SAR-Only
    
    print(f"\n🏃 Fine-tuning pour {num_epochs} epochs...")
    print(f"   Mode SAR-Only activé dans {sar_only_prob*100}% des cas")
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        sar_only_count = 0
        
        for patches, masks in train_loader:
            patches = patches.to(device)
            masks = masks.to(device)
            
            # 🔑 DROPOUT ALEATOIRE DES CANAUX OPTIQUES
            # Simule des conditions nuageuses
            if random.random() < sar_only_prob:
                # Mode SAR-Only : mettre les canaux optiques à zéro
                patches[:, 5:18, :, :] = 0
                sar_only_count += 1
            
            # Forward
            outputs = model(pixel_values=patches).logits
            outputs_up = torch.nn.functional.interpolate(outputs, size=(128, 128), mode='bilinear')
            loss = criterion(outputs_up, masks)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation (test en mode Full et SAR-Only)
        model.eval()
        val_loss_full = 0.0
        val_iou_full = 0.0
        val_loss_sar = 0.0
        val_iou_sar = 0.0
        
        with torch.no_grad():
            for patches, masks in val_loader:
                patches = patches.to(device)
                masks = masks.to(device)
                
                # Test en mode Full
                outputs_full = model(pixel_values=patches).logits
                outputs_full_up = torch.nn.functional.interpolate(outputs_full, size=(128, 128), mode='bilinear')
                loss_full = criterion(outputs_full_up, masks)
                val_loss_full += loss_full.item()
                
                pred_full = outputs_full_up.argmax(dim=1)
                intersection_full = ((pred_full == masks) & (masks > 0)).sum().float()
                union_full = ((pred_full > 0) | (masks > 0)).sum().float()
                iou_full = (intersection_full / (union_full + 1e-6)).item()
                val_iou_full += iou_full
                
                # Test en mode SAR-Only
                patches_sar = patches.clone()
                patches_sar[:, 5:18, :, :] = 0
                outputs_sar = model(pixel_values=patches_sar).logits
                outputs_sar_up = torch.nn.functional.interpolate(outputs_sar, size=(128, 128), mode='bilinear')
                loss_sar = criterion(outputs_sar_up, masks)
                val_loss_sar += loss_sar.item()
                
                pred_sar = outputs_sar_up.argmax(dim=1)
                intersection_sar = ((pred_sar == masks) & (masks > 0)).sum().float()
                union_sar = ((pred_sar > 0) | (masks > 0)).sum().float()
                iou_sar = (intersection_sar / (union_sar + 1e-6)).item()
                val_iou_sar += iou_sar
        
        val_loss_full /= len(val_loader)
        val_iou_full /= len(val_loader)
        val_loss_sar /= len(val_loader)
        val_iou_sar /= len(val_loader)
        
        print(f"Epoch {epoch+1:2d}/{num_epochs} | Train Loss: {train_loss:.4f} | SAR-Only: {sar_only_count/len(train_loader)*100:.1f}%")
        print(f"   Full mode    - Val Loss: {val_loss_full:.4f}, IoU: {val_iou_full:.4f}")
        print(f"   SAR-Only mode - Val Loss: {val_loss_sar:.4f}, IoU: {val_iou_sar:.4f}")
        
        # Sauvegarde du meilleur modèle
        if val_iou_sar > best_iou:
            best_iou = val_iou_sar
            torch.save(model.state_dict(), "checkpoints/segformer_sar_robust.pt")
            print(f"  ✅ Meilleur modèle sauvegardé (SAR-Only IoU: {val_iou_sar:.4f})")
    
    print("\n" + "=" * 60)
    print(f"✅ Fine-tuning terminé!")
    print(f"   Meilleur IoU SAR-Only: {best_iou:.4f}")
    print(f"   Modèle: checkpoints/segformer_sar_robust.pt")
    print("=" * 60)

if __name__ == "__main__":
    finetune_sar_only()