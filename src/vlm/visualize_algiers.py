import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

OUT_DIR = "outputs/algiers"

with rasterio.open(f"{OUT_DIR}/algiers_flood_prob.tif") as src:
    prob_map = src.read(1)

with rasterio.open(f"{OUT_DIR}/algiers_flood_mask.tif") as src:
    flood_map = src.read(1)

with rasterio.open("data/MHIA_Algiers/algiers_s2_post.tif") as src:
    s2 = src.read().astype(np.float32)

# Vérifier les valeurs S2
s2 = np.nan_to_num(s2, nan=0.0)
print(f"S2 min={s2.min():.1f} max={s2.max():.1f} mean={s2.mean():.1f}")

# RGB robuste — percentile stretch
def stretch(band, low=2, high=98):
    p_low  = np.percentile(band[band > 0], low)
    p_high = np.percentile(band[band > 0], high)
    out = (band - p_low) / (p_high - p_low + 1e-6)
    return np.clip(out, 0, 1)

# S2 bands : [B2, B3, B4, B8, B11, B12] → indices 0,1,2,3,4,5
# RGB = B4(idx2), B3(idx1), B2(idx0)
red   = stretch(s2[2])
green = stretch(s2[1])
blue  = stretch(s2[0])
rgb   = np.stack([red, green, blue], axis=-1)

print(f"RGB min={rgb.min():.3f} max={rgb.max():.3f}")

fig, axes = plt.subplots(1, 3, figsize=(20, 8))
fig.suptitle("MHIA-VLM — Détection d'inondations\nAlgiers, Octobre 2021",
             fontsize=15, fontweight='bold')

# 1. RGB
axes[0].imshow(rgb)
axes[0].set_title("Sentinel-2 RGB\n(post-event, oct. 2021)", fontsize=11)
axes[0].axis('off')

# 2. Probabilité — zoomer sur les valeurs utiles
vmax = np.percentile(prob_map, 99.5)
im = axes[1].imshow(prob_map, cmap='hot', vmin=0, vmax=max(vmax, 0.1))
axes[1].set_title(f"Probabilité d'inondation\n(Flood-Full 22ch, IoU=0.787)", fontsize=11)
axes[1].axis('off')
plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label='P(flood)')

# 3. Overlay
axes[2].imshow(rgb)
overlay = np.zeros((*flood_map.shape, 4), dtype=np.float32)
overlay[flood_map == 1] = [0.0, 0.6, 1.0, 0.8]
axes[2].imshow(overlay)
axes[2].set_title(f"Zones inondées détectées\n({flood_map.sum():,} pixels · {flood_map.mean()*100:.2f}% surface)", fontsize=11)
axes[2].axis('off')
patch = mpatches.Patch(color=[0, 0.6, 1.0], label='Flood détecté')
axes[2].legend(handles=[patch], loc='lower right', fontsize=10)

plt.tight_layout()
out_path = f"{OUT_DIR}/algiers_flood_result_v2.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"✅ Figure sauvegardée : {out_path}")