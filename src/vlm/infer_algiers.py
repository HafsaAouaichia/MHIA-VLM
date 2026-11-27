"""
Inférence Algiers — Flood detection avec Flood-Full 22ch
Produit une carte de flood sur toute la zone Algiers
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.transform import from_origin
import sys
sys.path.insert(0, '.')
from src.models.segformer_22ch import build_segformer_22ch

# ── Config ─────────────────────────────────────────────────
PATCHES_PATH = "data/algiers_patches/algiers_patches.npy"
COORDS_PATH  = "data/algiers_patches/algiers_coords.npy"
MODEL_PATH   = "outputs/best_segformer_flood_full.pt"
OUT_DIR      = "outputs/algiers"
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_SIZE = 128
STRIDE     = 64
BATCH_SIZE = 16
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Device: {DEVICE}")

    # ── Charger patches ────────────────────────────────────
    patches = np.load(PATCHES_PATH)  # (N, 22, 128, 128)
    coords  = np.load(COORDS_PATH)   # (N, 2)
    print(f"Patches chargés : {patches.shape}")

    # ── Charger modèle ─────────────────────────────────────
    model = build_segformer_22ch().to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    print(f"Modèle chargé : {MODEL_PATH}")

    # ── Inférence par batch ────────────────────────────────
    # Reconstruction de la carte complète
    with rasterio.open("data/MHIA_Algiers/algiers_s1_post.tif") as src:
        H, W = src.height, src.width
        transform = src.transform
        crs = src.crs

    prob_map  = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    n = len(patches)
    print(f"Inférence sur {n} patches...")

    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            batch = torch.from_numpy(patches[i:i+BATCH_SIZE]).float().to(DEVICE)
            logits = model(pixel_values=batch).logits  # (B, 2, 32, 32)
            logits_up = F.interpolate(logits, size=(PATCH_SIZE, PATCH_SIZE),
                                      mode='bilinear', align_corners=False)
            probs = torch.softmax(logits_up, dim=1)[:, 1].cpu().numpy()  # (B, 128, 128)

            for j, (row, col) in enumerate(coords[i:i+BATCH_SIZE]):
                prob_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE]  += probs[j]
                count_map[row:row+PATCH_SIZE, col:col+PATCH_SIZE] += 1.0

            if (i // BATCH_SIZE) % 20 == 0:
                print(f"  {i+len(batch)}/{n} patches traités...")

    # Moyenne sur les overlaps
    count_map = np.where(count_map == 0, 1, count_map)
    prob_map  = prob_map / count_map

    # Carte binaire (seuil 0.5)
    flood_map = (prob_map > 0.5).astype(np.uint8)

    print(f"\nRésultats :")
    print(f"  Pixels flood détectés : {flood_map.sum():,}")
    print(f"  % surface inondée     : {flood_map.mean()*100:.2f}%")
    print(f"  Prob max              : {prob_map.max():.4f}")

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

    with rasterio.open(f"{OUT_DIR}/algiers_flood_prob.tif", 'w', **profile) as dst:
        dst.write(prob_map[np.newaxis, :H, :W])
    print(f"✅ Carte probabilité sauvegardée : {OUT_DIR}/algiers_flood_prob.tif")

    profile['dtype'] = 'uint8'
    with rasterio.open(f"{OUT_DIR}/algiers_flood_mask.tif", 'w', **profile) as dst:
        dst.write(flood_map[np.newaxis, :H, :W])
    print(f"✅ Masque binaire sauvegardé     : {OUT_DIR}/algiers_flood_mask.tif")

    # ── Statistiques par zone ──────────────────────────────
    # Diviser en quadrants pour analyse spatiale
    h2, w2 = H//2, W//2
    zones = {
        'Nord-Ouest (côte)':     flood_map[:h2, :w2],
        'Nord-Est (côte)':       flood_map[:h2, w2:],
        'Sud-Ouest (Tell Atlas)': flood_map[h2:, :w2],
        'Sud-Est (Tell Atlas)':  flood_map[h2:, w2:],
    }
    print("\nDistribution spatiale des inondations :")
    for zone_name, zone_data in zones.items():
        pct = zone_data.mean() * 100
        print(f"  {zone_name:30s}: {pct:.2f}% inondé")

if __name__ == "__main__":
    main()