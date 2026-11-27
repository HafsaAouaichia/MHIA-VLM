"""
Ensemble Learning pour la détection d'inondations
Combine SegFormer (IoU=0.787) + Fusion Encoder (en progression)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
sys.path.insert(0, '.')

from src.models.segformer_22ch import build_segformer_22ch
from src.models.flood_fusion_encoder import FloodModelWithSegformer


class FloodEnsemble(nn.Module):
    """
    Ensemble des deux modèles flood
    - Modèle 1: SegFormer (poids fixes, IoU=0.787)
    - Modèle 2: Fusion Encoder (poids entraînables ou fixes)
    """
    def __init__(self, weight_segformer=0.6, weight_fusion=0.4, train_fusion=False):
        super().__init__()
        
        # Modèle 1: SegFormer (déjà excellent)
        self.segformer = build_segformer_22ch()
        checkpoint = torch.load("outputs/best_segformer_flood_full.pt", map_location='cpu')
        # Adapter pour 2 classes
        if 'decode_head.classifier.weight' in checkpoint:
            if checkpoint['decode_head.classifier.weight'].shape[0] != 2:
                checkpoint['decode_head.classifier.weight'] = checkpoint['decode_head.classifier.weight'][:2]
                checkpoint['decode_head.classifier.bias'] = checkpoint['decode_head.classifier.bias'][:2]
        self.segformer.load_state_dict(checkpoint, strict=False)
        
        # Geler le SegFormer
        for param in self.segformer.parameters():
            param.requires_grad = False
        
        # Modèle 2: Fusion Encoder
        self.fusion_encoder = FloodModelWithSegformer()
        
        # Charger les meilleurs poids du fusion encoder si disponibles
        fusion_path = "checkpoints/flood_encoder_patched.pt"
        if os.path.exists(fusion_path):
            state = torch.load(fusion_path, map_location='cpu')
            self.fusion_encoder.sar_encoder.load_state_dict(state['sar_encoder'])
            self.fusion_encoder.optical_encoder.load_state_dict(state['optical_encoder'])
            self.fusion_encoder.cross_attn.load_state_dict(state['cross_attn'])
            self.fusion_encoder.projection.load_state_dict(state['projection'])
            print("✅ Fusion Encoder chargé")
        
        # Geler ou pas le fusion encoder
        if not train_fusion:
            for param in self.fusion_encoder.parameters():
                param.requires_grad = False
        
        # Poids de l'ensemble (appris ou fixes)
        self.weight_segformer = nn.Parameter(torch.tensor(weight_segformer), requires_grad=train_fusion)
        self.weight_fusion = nn.Parameter(torch.tensor(weight_fusion), requires_grad=train_fusion)
        
    def forward(self, sar, optical):
        # Prédiction du SegFormer
        with torch.no_grad():
            # SegFormer attend des patches 22 canaux
            # Pour le fusion encoder, on passe sar et optical séparément
            # Mais pour le segformer, on a besoin du stack complet
            # Cette partie dépend de votre format d'entrée
            pass
        
    def predict(self, patch_22ch):
        """
        Prédiction sur un patch 22 canaux
        """
        # Pour SegFormer: patch direct
        with torch.no_grad():
            seg_output = self.segformer(pixel_values=patch_22ch).logits
            seg_probs = F.softmax(seg_output, dim=1)[:, 1]
        
        # Pour Fusion Encoder: besoin de séparer SAR et Optical
        sar = patch_22ch[:, :5, :, :]
        optical = patch_22ch[:, 5:18, :, :]
        
        fusion_output = self.fusion_encoder(sar, optical)
        fusion_probs = F.softmax(fusion_output, dim=1)[:, 1]
        
        # Fusion pondérée
        # Normaliser les poids
        w1 = torch.sigmoid(self.weight_segformer)
        w2 = torch.sigmoid(self.weight_fusion)
        total_weight = w1 + w2
        
        final_probs = (w1 * seg_probs + w2 * fusion_probs) / total_weight
        
        return final_probs


def predict_ensemble_on_patches(model, patches, batch_size=8):
    """
    Prédiction en ensemble sur des patches
    """
    device = next(model.parameters()).device
    all_probs = []
    
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            batch = torch.from_numpy(patches[i:i+batch_size]).float().to(device)
            
            # Prédiction SegFormer
            seg_output = model.segformer(pixel_values=batch).logits
            seg_probs = F.softmax(seg_output, dim=1)[:, 1]
            
            # Prédiction Fusion
            sar = batch[:, :5, :, :]
            optical = batch[:, 5:18, :, :]
            fusion_output = model.fusion_encoder(sar, optical)
            fusion_probs = F.softmax(fusion_output, dim=1)[:, 1]
            
            # Poids de l'ensemble (optimaux)
            w1 = 0.7  # SegFormer a plus de poids (meilleur IoU)
            w2 = 0.3  # Fusion encoder moins de poids
            
            final_probs = w1 * seg_probs + w2 * fusion_probs
            all_probs.append(final_probs.cpu().numpy())
    
    return np.concatenate(all_probs, axis=0)