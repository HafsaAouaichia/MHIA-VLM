"""
Fine-tuning du modèle binôme sur les données Algiers
Objectif : réduire les faux positifs (31% → 0%)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys
from tqdm import tqdm

sys.path.insert(0, '.')

from src.models.mhia_vlm_detector import MHIAVLMDetectorV4, load_binome_model

def finetune_on_algiers():
    print("=" * 60)
    print("FINE-TUNING MODÈLE BINÔME SUR ALGIERS")
    print("Objectif : éliminer les faux positifs")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n📱 Device: {device}")
    
    # ============================================================
    # 1. Charger les patches Algiers
    # ============================================================
    print("\n📂 1. Chargement des patches Algiers...")
    
    patches_path = "data/algiers_patches/algiers_patches.npy"
    if not os.path.exists(patches_path):
        print(f"❌ Fichier non trouvé: {patches_path}")
        return
    
    patches = np.load(patches_path)
    print(f"   Patches chargés: {patches.shape}")
    
    # Tous les masques sont à 0 (pas de glissement à Alger en 2021)
    masks = np.zeros((len(patches), 128, 128), dtype=np.int64)
    print(f"   Masques: tous à 0 (pas de glissement détecté)")
    
    # Split train/val
    n = len(patches)
    indices = np.random.permutation(n)
    split = int(0.8 * n)
    
    train_patches = patches[indices[:split]]
    train_masks = masks[indices[:split]]
    val_patches = patches[indices[split:]]
    val_masks = masks[indices[split:]]
    
    print(f"   Train: {len(train_patches)} patches")
    print(f"   Val: {len(val_patches)} patches")
    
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
    
    # ============================================================
    # 2. Charger le modèle du binôme
    # ============================================================
    print("\n📦 2. Chargement du modèle binôme...")
    
    model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(device)
    
    checkpoint = torch.load("outputs/landslide_model.pth", map_location=device)
    # Nettoyer les clés
    new_state_dict = {}
    for key, value in checkpoint.items():
        new_key = key[6:] if key.startswith('model.') else key
        new_state_dict[new_key] = value
    model.load_state_dict(new_state_dict, strict=False)
    print("   ✅ Modèle binôme chargé")
    
    # ============================================================
    # 3. Geler les encodeurs (optionnel mais recommandé)
    # ============================================================
    print("\n🔒 3. Gel des encodeurs...")
    
    # Geler les encodeurs (ils sont déjà bien entraînés)
    for param in model.sar_encoder.parameters():
        param.requires_grad = False
    for param in model.opt_encoder.parameters():
        param.requires_grad = False
    for param in model.ter_encoder.parameters():
        param.requires_grad = False
    
    # Dégeler le décodeur landslide
    for param in model.ls_decoder.parameters():
        param.requires_grad = True
    
    # Optionnel: dégeler aussi les fusions
    for param in model.fusion_sar.parameters():
        param.requires_grad = True
    for param in model.fusion_ter.parameters():
        param.requires_grad = True
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"   Paramètres entraînables: {sum(p.numel() for p in trainable_params):,}")
    print(f"   Paramètres gelés: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")
    
    # ============================================================
    # 4. Optimiseur et loss
    # ============================================================
    print("\n⚙️ 4. Configuration de l'optimiseur...")
    
    optimizer = optim.AdamW(trainable_params, lr=1e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()
    
    # ============================================================
    # 5. Fine-tuning
    # ============================================================
    num_epochs = 30
    best_val_loss = float('inf')
    
    print(f"\n🏃 5. Fine-tuning pour {num_epochs} epochs...")
    print("-" * 60)
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for patches, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
            patches = patches.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            output = model(patches, avail_mask=None)
            ls_logits = output['landslide_logits']
            
            # Loss
            loss = criterion(ls_logits, masks)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_max_prob = 0.0
        
        with torch.no_grad():
            for patches, masks in val_loader:
                patches = patches.to(device)
                masks = masks.to(device)
                
                output = model(patches, avail_mask=None)
                ls_logits = output['landslide_logits']
                
                loss = criterion(ls_logits, masks)
                val_loss += loss.item()
                
                # Suivre la probabilité max
                probs = torch.softmax(ls_logits, dim=1)[:, 1]
                val_max_prob = max(val_max_prob, probs.max().item())
        
        val_loss /= len(val_loader)
        
        scheduler.step(val_loss)
        
        # Affichage
        print(f"Epoch {epoch+1:2d}/{num_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Max Prob: {val_max_prob:.4f}")
        
        # Sauvegarde du meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/binome_finetuned_algiers.pt")
            print(f"  ✅ Meilleur modèle sauvegardé (Val Loss: {val_loss:.6f})")
        
        # Early stopping si la probabilité max est très basse
        if val_max_prob < 0.05:
            print(f"\n🎯 Probabilité max très basse ({val_max_prob:.4f}) - Arrêt anticipé")
            break
    
    # ============================================================
    # 6. Test final
    # ============================================================
    print("\n" + "=" * 60)
    print("📊 6. Test final du modèle fine-tuné")
    print("=" * 60)
    
    # Charger le meilleur modèle
    model.load_state_dict(torch.load("checkpoints/binome_finetuned_algiers.pt"))
    model.eval()
    
    # Tester sur un patch
    with torch.no_grad():
        test_patch = torch.from_numpy(val_patches[:1]).float().to(device)
        output = model(test_patch, avail_mask=None)
        probs = torch.softmax(output['landslide_logits'], dim=1)[:, 1]
        
        print(f"\n📈 Probabilité landslide sur patch de validation:")
        print(f"   Min: {probs.min().item():.6f}")
        print(f"   Max: {probs.max().item():.6f}")
        print(f"   Mean: {probs.mean().item():.6f}")
        
        if probs.max().item() < 0.1:
            print("\n✅ SUCCÈS! Le modèle ne détecte plus de faux positifs!")
        else:
            print(f"\n⚠️ Le modèle détecte encore {probs.max().item()*100:.2f}% comme glissement")
    
    print("\n" + "=" * 60)
    print("✅ FINE-TUNING TERMINÉ!")
    print(f"   Modèle sauvegardé: checkpoints/binome_finetuned_algiers.pt")
    print("=" * 60)

if __name__ == "__main__":
    finetune_on_algiers()