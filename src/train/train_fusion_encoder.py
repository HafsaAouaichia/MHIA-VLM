"""
Entraînement du Fusion Encoder (Section 3.5.1 du TDD)
Avec distillation des deux SegFormers (Flood + Landslide)
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys

sys.path.insert(0, '.')

from src.models.fusion_encoder import SimpleFusionEncoder
from src.models.segformer_22ch import build_segformer_22ch

def train_fusion_encoder():
    print("=" * 60)
    print("ENTRAÎNEMENT DU FUSION ENCODER")
    print("Distillation: SegFormer Flood + SegFormer Landslide")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Charger les données
    print("\n📂 Chargement des données...")
    train_patches = np.load("data/fusion_training/train_patches.npy")
    train_masks = np.load("data/fusion_training/train_masks.npy")
    val_patches = np.load("data/fusion_training/val_patches.npy")
    val_masks = np.load("data/fusion_training/val_masks.npy")
    
    print(f"Train: {len(train_patches)} patches")
    print(f"Val: {len(val_patches)} patches")
    print(f"Train shape: {train_patches.shape}")
    
    # Datasets
    train_dataset = TensorDataset(
        torch.from_numpy(train_patches).float(),
        torch.from_numpy(train_masks).long()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(val_patches).float(),
        torch.from_numpy(val_masks).long()
    )
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # Fusion Encoder (à entraîner)
    fusion_encoder = SimpleFusionEncoder().to(device)
    
    # SegFormer Flood (déjà entraîné, sera gelé)
    segformer_flood = build_segformer_22ch().to(device)
    flood_path = "outputs/best_segformer_flood_full.pt"
    if os.path.exists(flood_path):
        state_dict = torch.load(flood_path, map_location=device)
        # Adapter la dernière couche pour 2 classes
        if 'decode_head.classifier.weight' in state_dict:
            old_weight = state_dict['decode_head.classifier.weight']
            if old_weight.shape[0] != 2:
                state_dict['decode_head.classifier.weight'] = old_weight[:2]
            old_bias = state_dict['decode_head.classifier.bias']
            if old_bias.shape[0] != 2:
                state_dict['decode_head.classifier.bias'] = old_bias[:2]
        segformer_flood.load_state_dict(state_dict, strict=False)
        print("✅ SegFormer Flood chargé")
    else:
        print(f"❌ SegFormer Flood non trouvé: {flood_path}")
        return
    
    # SegFormer Landslide (déjà entraîné, sera gelé)
    segformer_landslide = build_segformer_22ch().to(device)
    landslide_path = "outputs/best_landslide_l4s.pt"
    if os.path.exists(landslide_path):
        state_dict = torch.load(landslide_path, map_location=device)
        if 'decode_head.classifier.weight' in state_dict:
            old_weight = state_dict['decode_head.classifier.weight']
            if old_weight.shape[0] != 2:
                state_dict['decode_head.classifier.weight'] = old_weight[:2]
            old_bias = state_dict['decode_head.classifier.bias']
            if old_bias.shape[0] != 2:
                state_dict['decode_head.classifier.bias'] = old_bias[:2]
        segformer_landslide.load_state_dict(state_dict, strict=False)
        print("✅ SegFormer Landslide chargé")
    else:
        print(f"❌ SegFormer Landslide non trouvé: {landslide_path}")
        return
    
    # Geler les deux SegFormers
    for param in segformer_flood.parameters():
        param.requires_grad = False
    for param in segformer_landslide.parameters():
        param.requires_grad = False
    
    print(f"\n📊 Paramètres à entraîner:")
    print(f"   Fusion Encoder: {sum(p.numel() for p in fusion_encoder.parameters()):,}")
    print(f"   SegFormer Flood (gelé): {sum(p.numel() for p in segformer_flood.parameters()):,}")
    print(f"   SegFormer Landslide (gelé): {sum(p.numel() for p in segformer_landslide.parameters()):,}")
    
    # Optimiseur (seulement fusion encoder)
    optimizer = optim.AdamW(fusion_encoder.parameters(), lr=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss()
    
    num_epochs = 100
    best_val_iou = 0.0
    
    print(f"\n🏃 Entraînement pour {num_epochs} epochs...")
    print(f"   Loss = Loss_flood + Loss_landslide\n")
    
    for epoch in range(num_epochs):
        fusion_encoder.train()
        train_loss = 0.0
        train_loss_flood = 0.0
        train_loss_landslide = 0.0
        
        for patches, masks in train_loader:
            patches = patches.to(device)
            masks = masks.to(device)
            
            # Séparer SAR (5 canaux) et Optical (13 canaux)
            sar = patches[:, :5, :, :]
            optical = patches[:, 5:18, :, :]
            
            # Forward fusion encoder
            fused = fusion_encoder(sar, optical)
            
            # Forward segformer flood
            outputs_flood = segformer_flood(pixel_values=fused).logits
            outputs_flood_up = F.interpolate(outputs_flood, size=(128, 128), mode='bilinear', align_corners=False)
            loss_flood = criterion(outputs_flood_up, masks)
            
            # Forward segformer landslide
            outputs_landslide = segformer_landslide(pixel_values=fused).logits
            outputs_landslide_up = F.interpolate(outputs_landslide, size=(128, 128), mode='bilinear', align_corners=False)
            loss_landslide = criterion(outputs_landslide_up, masks)
            
            # Loss totale (somme des deux)
            loss = loss_flood + loss_landslide
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_loss_flood += loss_flood.item()
            train_loss_landslide += loss_landslide.item()
        
        train_loss /= len(train_loader)
        train_loss_flood /= len(train_loader)
        train_loss_landslide /= len(train_loader)
        
        # Validation (utiliser segformer flood pour l'évaluation)
        fusion_encoder.eval()
        val_loss = 0.0
        val_iou = 0.0
        
        with torch.no_grad():
            for patches, masks in val_loader:
                patches = patches.to(device)
                masks = masks.to(device)
                
                sar = patches[:, :5, :, :]
                optical = patches[:, 5:18, :, :]
                
                fused = fusion_encoder(sar, optical)
                outputs = segformer_flood(pixel_values=fused).logits
                outputs_up = F.interpolate(outputs, size=(128, 128), mode='bilinear', align_corners=False)
                
                loss = criterion(outputs_up, masks)
                val_loss += loss.item()
                
                pred = outputs_up.argmax(dim=1)
                intersection = ((pred == masks) & (masks > 0)).sum().float()
                union = ((pred > 0) | (masks > 0)).sum().float()
                iou = (intersection / (union + 1e-6)).item()
                val_iou += iou
        
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        
        scheduler.step()
        
        print(f"Epoch {epoch+1:2d}/{num_epochs} | Loss: {train_loss:.4f} (Flood: {train_loss_flood:.4f}, Landslide: {train_loss_landslide:.4f}) | Val IoU: {val_iou:.4f}")
        
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(fusion_encoder.state_dict(), "checkpoints/fusion_encoder_best.pt")
            print(f"  ✅ Meilleur modèle sauvegardé (IoU: {val_iou:.4f})")
    
    print("\n" + "=" * 60)
    print(f"✅ Entraînement terminé!")
    print(f"   Meilleur IoU: {best_val_iou:.4f}")
    print(f"   Modèle: checkpoints/fusion_encoder_best.pt")
    print("=" * 60)

if __name__ == "__main__":
    train_fusion_encoder()