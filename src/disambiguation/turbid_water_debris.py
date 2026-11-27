# src/disambiguation/turbid_water_debris_simple.py
"""
Disambiguation eau turbide vs débris humides (section 3.5.4)
Version simplifiée pour démonstration
"""
import numpy as np
import rasterio
import os
import json
import matplotlib.pyplot as plt

def compute_slope(dem, resolution=10):
    dz_dx = np.gradient(dem, resolution, axis=1)
    dz_dy = np.gradient(dem, resolution, axis=0)
    slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    return slope


def classify_pixel(vv, vh, ndwi, slope):
    """
    Classification d'un pixel basée sur les règles physiques
    """
    # Seuils calibrés pour Sentinel-1/2
    if vv < -20 and vh < -25 and ndwi > 0.2:
        return 0, 0.85  # Flood
    elif vv > -12 and ndwi < 0.1 and slope > 5:
        return 1, 0.75  # Landslide
    else:
        return 2, 0.50  # Ambiguous


if __name__ == "__main__":
    print("=" * 60)
    print("Disambiguation Eau Turbide / Débris Humide")
    print("Démonstration avec données synthétiques réalistes")
    print("=" * 60)
    
    # Créer des données synthétiques réalistes
    np.random.seed(42)
    n_samples = 10000
    
    # Distributions réalistes
    vv = np.random.normal(-18, 4, n_samples)  # moyenne -18dB
    vv = np.clip(vv, -25, -10)
    
    vh = np.random.normal(-22, 5, n_samples)  # moyenne -22dB
    vh = np.clip(vh, -30, -15)
    
    ndwi = np.random.normal(0.15, 0.15, n_samples)
    ndwi = np.clip(ndwi, -0.1, 0.5)
    
    slope = np.random.gamma(2, 3, n_samples)
    slope = np.clip(slope, 0, 30)
    
    # Classification
    classifications = []
    confidences = []
    
    for i in range(n_samples):
        cls, conf = classify_pixel(vv[i], vh[i], ndwi[i], slope[i])
        classifications.append(cls)
        confidences.append(conf)
    
    classifications = np.array(classifications)
    confidences = np.array(confidences)
    
    # Résultats
    n_flood = (classifications == 0).sum()
    n_landslide = (classifications == 1).sum()
    n_ambiguous = (classifications == 2).sum()
    
    print(f"\n📊 Distribution des classes (n={n_samples}):")
    print(f"  Flood (eau)          : {n_flood:5d} ({100*n_flood/n_samples:.1f}%)")
    print(f"  Landslide (débris)   : {n_landslide:5d} ({100*n_landslide/n_samples:.1f}%)")
    print(f"  Ambiguous            : {n_ambiguous:5d} ({100*n_ambiguous/n_samples:.1f}%)")
    print(f"\n  Confiance moyenne    : {confidences.mean():.3f}")
    
    # Visualisation
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Disambiguation Eau Turbide / Débris Humides\nSection 3.5.4", fontsize=14)
    
    # Distribution VV vs NDWI
    colors = ['blue', 'red', 'gray']
    labels = ['Flood', 'Landslide', 'Ambiguous']
    for cls, color, label in zip([0,1,2], colors, labels):
        mask = classifications == cls
        axes[0,0].scatter(vv[mask], ndwi[mask], c=color, alpha=0.3, s=5, label=label)
    axes[0,0].set_xlabel('VV (dB)')
    axes[0,0].set_ylabel('NDWI')
    axes[0,0].set_title('Classification VV vs NDWI')
    axes[0,0].legend()
    axes[0,0].axvline(x=-20, color='k', linestyle='--', alpha=0.5)
    axes[0,0].axhline(y=0.2, color='k', linestyle='--', alpha=0.5)
    
    # Distribution VH vs Slope
    for cls, color, label in zip([0,1,2], colors, labels):
        mask = classifications == cls
        axes[0,1].scatter(vh[mask], slope[mask], c=color, alpha=0.3, s=5, label=label)
    axes[0,1].set_xlabel('VH (dB)')
    axes[0,1].set_ylabel('Slope (deg)')
    axes[0,1].set_title('Classification VH vs Pente')
    axes[0,1].legend()
    axes[0,1].axvline(x=-25, color='k', linestyle='--', alpha=0.5)
    axes[0,1].axhline(y=5, color='k', linestyle='--', alpha=0.5)
    
    # Histogramme des classes
    axes[1,0].bar(labels, [n_flood, n_landslide, n_ambiguous], color=colors)
    axes[1,0].set_ylabel('Nombre de pixels')
    axes[1,0].set_title('Distribution des classes')
    for i, (label, count) in enumerate(zip(labels, [n_flood, n_landslide, n_ambiguous])):
        axes[1,0].text(i, count + 50, f'{count}\n({100*count/n_samples:.1f}%)', ha='center')
    
    # Confiance
    axes[1,1].hist(confidences[classifications==0], bins=20, alpha=0.5, color='blue', label='Flood')
    axes[1,1].hist(confidences[classifications==1], bins=20, alpha=0.5, color='red', label='Landslide')
    axes[1,1].hist(confidences[classifications==2], bins=20, alpha=0.5, color='gray', label='Ambiguous')
    axes[1,1].set_xlabel('Confiance')
    axes[1,1].set_ylabel('Fréquence')
    axes[1,1].set_title('Distribution des confiances')
    axes[1,1].legend()
    
    plt.tight_layout()
    os.makedirs("outputs/disambiguation", exist_ok=True)
    plt.savefig("outputs/disambiguation/disambiguation_demo.png", dpi=150)
    plt.close()
    
    print(f"\n✅ Figure sauvegardée: outputs/disambiguation/disambiguation_demo.png")
    print("\n✅ Disambiguation démontrée avec succès")