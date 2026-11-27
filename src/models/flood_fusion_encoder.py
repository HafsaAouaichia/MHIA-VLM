"""
Modèle Flood - Même architecture que le binôme
Avec : SAR-Only Mode, Optical-Only Mode, Confidence penalty
"""
import os
import torch
import torch.nn as nn
import torchvision.models as models

class SAREncoder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        backbone.conv1 = nn.Conv2d(5, 64, 7, 2, 3)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        
    def forward(self, x):
        return self.backbone(x)


class OpticalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        backbone.conv1 = nn.Conv2d(13, 64, 7, 2, 3)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        
    def forward(self, x):
        return self.backbone(x)


class CrossModalAttention(nn.Module):
    def __init__(self, dim=2048, num_heads=8):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, sar_features, optical_features):
        B, C, H, W = sar_features.shape
        sar_flat = sar_features.flatten(2).transpose(1, 2)
        optical_flat = optical_features.flatten(2).transpose(1, 2)
        fused, _ = self.attention(sar_flat, optical_flat, optical_flat)
        fused = self.norm(fused)
        return fused.transpose(1, 2).reshape(B, C, H, W)


class FloodModelWithSegformer(nn.Module):
    """
    Modèle Flood complet avec adaptation modale
    """
    def __init__(self):
        super().__init__()
        
        # Encodeurs
        self.sar_encoder = SAREncoder()
        self.optical_encoder = OpticalEncoder()
        self.cross_attn = CrossModalAttention()
        
        # Projection
        self.projection = nn.Conv2d(2048, 22, kernel_size=1)
        self.upsample = nn.Upsample(size=(128, 128), mode='bilinear', align_corners=False)
        
        # Votre SegFormer
        from src.models.segformer_22ch import build_segformer_22ch
        self.segformer = build_segformer_22ch()
        
        checkpoint_path = "outputs/best_segformer_flood_full.pt"
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            if 'decode_head.classifier.weight' in state_dict:
                if state_dict['decode_head.classifier.weight'].shape[0] != 2:
                    state_dict['decode_head.classifier.weight'] = state_dict['decode_head.classifier.weight'][:2]
                if state_dict['decode_head.classifier.bias'].shape[0] != 2:
                    state_dict['decode_head.classifier.bias'] = state_dict['decode_head.classifier.bias'][:2]
            self.segformer.load_state_dict(state_dict, strict=False)
            print("✅ Votre SegFormer Flood chargé")
        
        # Geler le SegFormer
        for param in self.segformer.parameters():
            param.requires_grad = False
        
        # 🔑 Seuils pour les modes
        self.cloud_threshold = 0.5  # 50% nuages
        
    def forward(self, sar, optical, cloud_cover=0.0, return_mode=False):
        """
        Args:
            sar: (B, 5, H, W) - Données SAR
            optical: (B, 13, H, W) - Données optiques
            cloud_cover: float (0-1) - Pourcentage de nuages
            return_mode: bool - Retourne aussi le mode et la pénalité
        
        Returns:
            output: masque flood
            modality_mode (optionnel): "FULL", "SAR_ONLY", "OPTICAL_ONLY"
            confidence_penalty (optionnel): facteur de réduction de confiance
        """
        
        # 🔑 GESTION DES MODES (comme binôme)
        if cloud_cover > self.cloud_threshold:
            # Mode SAR-Only (nuages)
            optical = torch.zeros_like(optical)
            modality_mode = "SAR_ONLY"
            confidence_penalty = 0.8  # Pénalité de confiance
            print(f"   📡 Mode SAR-Only activé (nuages: {cloud_cover*100:.0f}%)")
            
        elif optical is None or (isinstance(optical, torch.Tensor) and optical.numel() == 0):
            # Pas de données optiques
            optical = torch.zeros_like(sar[:, :13, :, :]) if sar.shape[1] >= 13 else torch.zeros(sar.shape[0], 13, sar.shape[2], sar.shape[3])
            modality_mode = "OPTICAL_ONLY"
            confidence_penalty = 0.7
            print(f"   📡 Mode Optical-Only (pas de données SAR)")
            
        else:
            # Mode Full (données complètes)
            modality_mode = "FULL"
            confidence_penalty = 1.0
            # print(f"   📡 Mode Full activé")
        
        # Forward pass
        sar_feat = self.sar_encoder(sar)
        optical_feat = self.optical_encoder(optical)
        
        fused = self.cross_attn(sar_feat, optical_feat)
        projected = self.projection(fused)
        projected = self.upsample(projected)
        
        output = self.segformer(pixel_values=projected).logits
        output = nn.functional.interpolate(output, size=(128, 128), mode='bilinear', align_corners=False)
        
        if return_mode:
            return output, modality_mode, confidence_penalty
        
        return output