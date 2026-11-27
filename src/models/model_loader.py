"""
Chargeur unifié de tous les modèles
"""
import torch
import sys
sys.path.insert(0, '.')

def load_all_models(device):
    """Charge tous les modèles disponibles"""
    models = {}
    
    # 1. Flood ensemble
    print("📦 Chargement Flood ensemble...")
    from src.models.ensemble_2_models import FloodEnsemble2
    models['flood_ensemble'] = FloodEnsemble2().to(device)
    models['flood_ensemble'].eval()
    
    # 2. Landslide SegFormer
    print("📦 Chargement Landslide SegFormer...")
    from src.models.segformer_22ch import build_segformer_22ch
    models['landslide_segformer'] = build_segformer_22ch().to(device)
    models['landslide_segformer'].load_state_dict(
        torch.load("checkpoints/best_segformer_l4s_22ch.pt", map_location=device)
    )
    models['landslide_segformer'].eval()
    
    # 3. Landslide binôme (si disponible)
    try:
        print("📦 Chargement Landslide binôme...")
        from src.models.binome_model import MHIAVLMDetectorV4, load_binome_model
        models['landslide_binome'] = load_binome_model(device)
        models['landslide_binome'].eval()
    except Exception as e:
        print(f"   ⚠️ Modèle binôme non disponible: {e}")
        models['landslide_binome'] = None
    
    return models