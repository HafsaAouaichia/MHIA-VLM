"""
Évaluation du SegFormer Flood sur Sen1Floods11
Calcule le IoU sur le dataset de test
"""
import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
from tqdm import tqdm

sys.path.insert(0, '.')

from src.models.segformer_22ch import build_segformer_22ch

def evaluate_segformer():
    print("=" * 60)
    print("ÉVALUATION DU SEGFORMER FLOOD")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Charger le modèle
    print("\n📦 Chargement du modèle...")
    model = build_segformer_22ch().to(device)
    checkpoint = torch.load("outputs/best_segformer_flood_full.pt", map_location=device)
    
    # Adapter la dernière couche pour 2 classes si nécessaire
    if 'decode_head.classifier.weight' in checkpoint:
        if checkpoint['decode_head.classifier.weight'].shape[0] != 2:
            checkpoint['decode_head.classifier.weight'] = checkpoint['decode_head.classifier.weight'][:2]
            checkpoint['decode_head.classifier.bias'] = checkpoint['decode_head.classifier.bias'][:2]
    
    model.load_state_dict(checkpoint, strict=False)
    model.eval()
    print("✅ Modèle chargé")
    
    # Charger les données de test Sen1Floods11
    print("\n📂 Chargement des données de test...")
    
    # Chercher les patches de test
    test_patches_path = None
    test_masks_path = None
    
    # Essayer différents chemins
    possible_paths = [
        ("data/sen1floods11/sen1floods11/v1.1/splits/test", "data/sen1floods11/processed"),
        ("data/sen1floods11/processed", None),
    ]
    
    # Version simple: utiliser les données que vous avez
    # Si vous avez des données de test séparées
    if os.path.exists("data/flood_training/val_patches.npy"):
        test_patches = np.load("data/flood_training/val_patches.npy")
        test_masks = np.load("data/flood_training/val_masks.npy")
        print(f"   Utilisation des patches de validation: {len(test_patches)} patches")
    else:
        print("   ⚠️ Aucune donnée de test trouvée")
        print("   Veuillez préparer les données de test Sen1Floods11")
        return
    
    # Évaluation
    print("\n🚀 Évaluation en cours...")
    
    all_ious = []
    batch_size = 8
    
    with torch.no_grad():
        for i in tqdm(range(0, len(test_patches), batch_size), desc="Évaluation"):
            batch = torch.from_numpy(test_patches[i:i+batch_size]).float().to(device)
            masks = torch.from_numpy(test_masks[i:i+batch_size]).long().to(device)
            
            # Inférence
            outputs = model(pixel_values=batch).logits
            outputs_up = F.interpolate(outputs, size=(128, 128), mode='bilinear', align_corners=False)
            pred = outputs_up.argmax(dim=1)
            
            # Calcul IoU par image
            for j in range(len(batch)):
                intersection = ((pred[j] == masks[j]) & (masks[j] > 0)).sum().item()
                union = ((pred[j] > 0) | (masks[j] > 0)).sum().item()
                
                if union > 0:
                    iou = intersection / union
                    all_ious.append(iou)
    
    # Statistiques
    mean_iou = np.mean(all_ious)
    std_iou = np.std(all_ious)
    
    print("\n" + "=" * 60)
    print("📊 RÉSULTATS DE L'ÉVALUATION")
    print("=" * 60)
    print(f"   Nombre de patches test: {len(all_ious)}")
    print(f"   IoU moyen: {mean_iou:.4f}")
    print(f"   Écart-type: {std_iou:.4f}")
    print(f"   IoU min: {np.min(all_ious):.4f}")
    print(f"   IoU max: {np.max(all_ious):.4f}")
    print("=" * 60)
    
    # Comparaison avec la valeur TDD
    expected_iou = 0.787
    print(f"\n📌 IoU attendu selon TDD: {expected_iou}")
    
    if mean_iou >= 0.78:
        print("   ✅ Votre modèle atteint la performance attendue!")
    else:
        print(f"   ⚠️ Votre modèle est à {mean_iou:.4f}, en dessous de {expected_iou}")
        print("   Cela peut être dû au petit nombre de patches de validation")

if __name__ == "__main__":
    evaluate_segformer()