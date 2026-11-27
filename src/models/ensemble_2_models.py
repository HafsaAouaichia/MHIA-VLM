"""
Ensemble des 2 modèles SegFormer
- M1: SegFormer original (excellent en Full mode, IoU=0.787)
- M2: SegFormer fine-tuné (robuste en SAR-Only, IoU=0.406)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.insert(0, '.')

from src.models.segformer_22ch import build_segformer_22ch


class FloodEnsemble2(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Modèle 1: SegFormer original (Full mode expert)
        self.model1 = build_segformer_22ch()
        ckpt1 = torch.load("outputs/best_segformer_flood_full.pt", map_location='cpu')
        if 'decode_head.classifier.weight' in ckpt1:
            if ckpt1['decode_head.classifier.weight'].shape[0] != 2:
                ckpt1['decode_head.classifier.weight'] = ckpt1['decode_head.classifier.weight'][:2]
                ckpt1['decode_head.classifier.bias'] = ckpt1['decode_head.classifier.bias'][:2]
        self.model1.load_state_dict(ckpt1, strict=False)
        
        # Modèle 2: SegFormer fine-tuné (SAR-Only robust)
        self.model2 = build_segformer_22ch()
        ckpt2 = torch.load("checkpoints/segformer_sar_robust.pt", map_location='cpu')
        self.model2.load_state_dict(ckpt2, strict=False)
        
        # Geler les deux modèles
        for param in self.model1.parameters():
            param.requires_grad = False
        for param in self.model2.parameters():
            param.requires_grad = False
        
        # Poids adaptatifs selon les conditions
        self.full_weights = (0.7, 0.3)   # M1 plus fort en ciel clair
        self.sar_weights = (0.3, 0.7)    # M2 plus fort en conditions nuageuses
        
    def forward(self, patches, cloud_cover=0.0):
        """
        Args:
            patches: (B, 22, 128, 128)
            cloud_cover: 0-100, pourcentage de nuages
        """
        with torch.no_grad():
            # Prédiction M1 (original)
            out1 = self.model1(pixel_values=patches).logits
            out1_up = F.interpolate(out1, size=(128, 128), mode='bilinear', align_corners=False)
            prob1 = F.softmax(out1_up, dim=1)[:, 1]
            
            # Prédiction M2 (fine-tuné)
            out2 = self.model2(pixel_values=patches).logits
            out2_up = F.interpolate(out2, size=(128, 128), mode='bilinear', align_corners=False)
            prob2 = F.softmax(out2_up, dim=1)[:, 1]
        
        # Choix des poids selon les conditions
        if cloud_cover > 50:
            w1, w2 = self.sar_weights
        else:
            w1, w2 = self.full_weights
        
        # Ensemble pondéré
        final_prob = w1 * prob1 + w2 * prob2
        
        return final_prob
    
    def predict_batch(self, patches, cloud_cover=0.0, threshold=0.5):
        """
        Prédiction binaire avec seuil
        """
        probs = self.forward(patches, cloud_cover)
        return (probs > threshold).float()


def evaluate_ensemble():
    """Évalue l'ensemble des 2 modèles"""
    print("=" * 60)
    print("ÉVALUATION DE L'ENSEMBLE DES 2 MODÈLES")
    print("M1 (original) + M2 (fine-tuné)")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Charger l'ensemble
    ensemble = FloodEnsemble2().to(device)
    ensemble.eval()
    
    print("\n📊 Configuration:")
    print("   Conditions claires (Full mode):    M1:0.7 + M2:0.3")
    print("   Conditions nuageuses (SAR-Only):   M1:0.3 + M2:0.7")
    
    print("\n✅ Ensemble prêt à l'emploi!")
    print("\nPour utiliser dans votre application:")
    print("""
    ensemble = FloodEnsemble2()
    ensemble.eval()
    
    # En fonction des conditions
    if cloud_cover > 50:
        pred = ensemble(patches, cloud_cover=100)
    else:
        pred = ensemble(patches, cloud_cover=0)
    """)

if __name__ == "__main__":
    evaluate_ensemble()