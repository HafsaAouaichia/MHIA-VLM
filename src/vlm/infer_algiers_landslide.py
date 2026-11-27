"""
Inférence Algiers — Landslide detection avec Landslide-L4S 22ch
Version optimisée mémoire (charge les patches par chunks)
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
import sys
sys.path.insert(0, '.')
from src.models.segformer_22ch import build_segformer_22ch

# ── Config ─────────────────────────────────────────────────
PATCHES_PATH = "data/algiers_patches/algiers_patches.npy"
COORDS_PATH  = "data/algiers_patches/algiers_coords.npy"
MODEL_PATH   = "checkpoints/best_segformer_l4s_22ch.pt"
OUT_DIR      = "outputs/algiers"
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_SIZE = 128
BATCH_SIZE = 8  # Réduit pour éviter OOM
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Device: {DEVICE}")
    
    # Vérifier VRAM disponible
    if DEVICE.type == "cuda":
        free_mem = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
        print(f"VRAM disponible: {free_mem/1e9:.1f} GB")
    
    # ── Charger les coordonnées (petit fichier) ────────────
    coords = np.load(COORDS_PATH)  # (3672, 2)
    n_patches = len(coords)
    print(f"Nombre de patches: {n_patches}")
    
    # ── Charger modèle ─────────────────────────────────────
    model = build_segformer_22ch().to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"Modèle landslide chargé: {MODEL_PATH}")
    
    # ── Dimensions de l'image ─────────────────────────────
    with rasterio.open("data/MHIA_Algiers/algiers_s1_post.tif") as src:
        H, W = src.height, src.width
        transform = src.transform
        crs = src.crs
    print(f"Image: {H}×{W} pixels")
    
    # ── Inférence en mémoire mappée (load par chunks) ─────
    # Ouvrir le fichier des patches en mode mémoire mappée
    patches_mmap = np.load(PATCHES_PATH, mmap_mode='r')
    
    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    
    print(f"\nInférence landslide sur {n_patches} patches (batch_size={BATCH_SIZE})...")
    
    with torch.no_grad():
        for i in range(0, n_patches, BATCH_SIZE):
            # Charger un batch de patches
            batch_patches = []
            batch_coords = []
            
            for j in range(i, min(i+BATCH_SIZE, n_patches)):
                patch = patches_mmap[j].copy()  # (22, 128, 128)
                batch_patches.append(patch)
                batch_coords.append(coords[j])
            
            batch_tensor = torch.from_numpy(np.array(batch_patches)).float().to(DEVICE)
            
            # Forward
            logits = model(pixel_values=batch_tensor).logits
            logits_up = F.interpolate(logits, size=(PATCH_SIZE, PATCH_SIZE),
                                      mode='bilinear', align_corners=False)
            probs = torch.softmax(logits_up, dim=1)[:, 1].cpu().numpy()
            
            # Accumuler
            for j, (row, col) in enumerate(batch_coords):
                prob_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE] += probs[j]
                count_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE] += 1.0
            
            # Libérer mémoire
            del batch_tensor
            torch.cuda.empty_cache()
            
            if (i // BATCH_SIZE) % 20 == 0:
                print(f"  {min(i+BATCH_SIZE, n_patches)}/{n_patches} patches traités...")
    
    # Fermer le fichier mmap
    del patches_mmap
    
    # Moyenne
    count_map = np.where(count_map == 0, 1, count_map)
    prob_map = prob_map / count_map
    landslide_map = (prob_map > 0.5).astype(np.uint8)
    
    print(f"\n{'='*60}")
    print("RÉSULTATS LANDSLIDE - ALGIERS")
    print("=" * 60)
    print(f"Pixels glissement détectés: {landslide_map.sum():,}")
    print(f"Pourcentage surface: {landslide_map.mean()*100:.4f}%")
    print(f"Probabilité max: {prob_map.max():.4f}")
    if landslide_map.sum() > 0:
        print(f"Probabilité moyenne (sur détections): {prob_map[landslide_map>0].mean():.4f}")
    
    # ── Sauvegarder GeoTIFF ────────────────────────────────
    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'width': W,
        'height': H,
        'count': 1,
        'crs': crs,
        'transform': transform,
        'compress': 'lzw',
    }
    
    prob_path = f"{OUT_DIR}/algiers_landslide_prob.tif"
    with rasterio.open(prob_path, 'w', **profile) as dst:
        dst.write(prob_map[np.newaxis, :H, :W])
    print(f"\n✅ Carte probabilité: {prob_path}")
    
    profile['dtype'] = 'uint8'
    mask_path = f"{OUT_DIR}/algiers_landslide_mask.tif"
    with rasterio.open(mask_path, 'w', **profile) as dst:
        dst.write(landslide_map[np.newaxis, :H, :W])
    print(f"✅ Masque binaire: {mask_path}")
    
    # Statistiques par zone
    h2, w2 = H//2, W//2
    zones = {
        'Nord-Ouest (côte)': landslide_map[:h2, :w2],
        'Nord-Est (côte)': landslide_map[:h2, w2:],
        'Sud-Ouest (Tell Atlas)': landslide_map[h2:, :w2],
        'Sud-Est (Tell Atlas)': landslide_map[h2:, w2:],
    }
    print("\nDistribution spatiale des glissements:")
    for zone_name, zone_data in zones.items():
        pct = zone_data.mean() * 100
        print(f"  {zone_name:30s}: {pct:.4f}%")
    
    print("\n✅ Inférence landslide terminée")

if __name__ == "__main__":
    main()