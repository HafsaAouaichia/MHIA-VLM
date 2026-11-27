# test_binome_on_bologhine.py
"""
Test du modèle binôme sur Bologhine avec données adaptées
"""
import torch
import numpy as np
import sys
import h5py

sys.path.insert(0, '.')

from src.models.mhia_vlm_detector import MHIAVLMDetectorV4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# 1. Charger les données préparées
print("\n📂 Chargement données Bologhine...")
with h5py.File("data/bologhine_for_binome/bologhine.h5", 'r') as hf:
    img_14ch = hf['img'][()]  # (128, 128, 14)

print(f"   Shape: {img_14ch.shape}")
img_14ch = img_14ch.transpose(2, 0, 1)  # (14, 128, 128)

# 2. Charger le modèle binôme
print("\n📦 Chargement modèle binôme...")
model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(DEVICE)
checkpoint = torch.load("outputs/landslide_model.pth", map_location=DEVICE)
new_state_dict = {k[6:] if k.startswith('model.') else k: v for k, v in checkpoint.items()}
model.load_state_dict(new_state_dict, strict=False)
model.eval()
print("✅ Modèle chargé")

# 3. Convertir en tensor
# Le modèle binôme attend 14 canaux, pas 22
patch = torch.from_numpy(img_14ch).float().unsqueeze(0).to(DEVICE)

print(f"   Patch shape: {patch.shape}")

# 4. Inférence
print("\n🚀 Inférence...")
with torch.no_grad():
    # Pour le modèle binôme, on doit peut-être passer SAR et Optical séparément
    # Mais il attend des canaux spécifiques
    # Essayons avec le patch complet
    try:
        output = model(patch, avail_mask=None)
        ls_logits = output['landslide_logits']
        probs = torch.softmax(ls_logits, dim=1)[:, 1]
    except:
        # Alternative: passer SAR et Optical séparés
        sar = patch[:, :5, :, :]
        optical = patch[:, 5:18, :, :] if patch.shape[1] >= 18 else patch[:, 5:, :, :]
        output = model(sar, optical)
        probs = torch.softmax(output['landslide_logits'], dim=1)[:, 1]

probs_np = probs.cpu().numpy()[0]

print(f"\n📊 RÉSULTATS:")
print(f"   Probabilité glissement - min: {probs_np.min():.6f}")
print(f"   Probabilité glissement - max: {probs_np.max():.6f}")
print(f"   Probabilité glissement - mean: {probs_np.mean():.6f}")

if probs_np.max() > 0.5:
    print(f"\n✅ DÉTECTION CONFIRMÉE! {probs_np.max()*100:.1f}%")
else:
    print(f"\n❌ Pas de détection ({probs_np.max()*100:.2f}%)")