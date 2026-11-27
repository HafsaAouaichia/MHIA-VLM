# prepare_data_for_binome.py
"""
Préparation des données Algiers November pour le modèle binôme
"""
import numpy as np
import rasterio
import h5py
import os

def prepare_algiers_for_binome():
    print("=" * 60)
    print("PRÉPARATION ALGIERS NOVEMBER POUR MODÈLE BINÔME")
    print("=" * 60)
    
    # 1. Charger les données Algiers November
    print("\n📂 Chargement données Algiers November...")
    data_dir = "data/MHIA_Algiers_November"
    
    with rasterio.open(f"{data_dir}/algiers_nov_s1_pre.tif") as src:
        s1_pre = src.read()
    with rasterio.open(f"{data_dir}/algiers_nov_s1_post.tif") as src:
        s1_post = src.read()
    with rasterio.open(f"{data_dir}/algiers_nov_dem.tif") as src:
        dem = src.read()
    
    # Pas de S2 pour novembre (ou mauvaise qualité)
    
    print(f"   S1_pre shape: {s1_pre.shape}")
    print(f"   S1_post shape: {s1_post.shape}")
    print(f"   DEM shape: {dem.shape}")
    
    # 2. Créer le stack 14 canaux (comme Landslide4Sense)
    # Le modèle binôme attend 14 canaux
    print("\n🔧 Création stack 14 canaux...")
    
    # Prendre un patch autour de Bologhine
    y, x = 3387, 850
    patch_size = 128
    y1 = y - patch_size//2
    y2 = y + patch_size//2
    x1 = x - patch_size//2
    x2 = x + patch_size//2
    
    # Stack 14 canaux (pour correspondre à Landslide4Sense)
    img_14ch = np.zeros((14, patch_size, patch_size), dtype=np.float32)
    
    # SAR
    img_14ch[0] = s1_pre[0, y1:y2, x1:x2]   # VV pre
    img_14ch[1] = s1_pre[1, y1:y2, x1:x2]   # VH pre
    img_14ch[2] = s1_post[0, y1:y2, x1:x2]  # VV post
    img_14ch[3] = s1_post[1, y1:y2, x1:x2]  # VH post
    
    # DEM (répété pour remplir)
    dem_patch = dem[0, y1:y2, x1:x2]
    for i in range(4, 14):
        img_14ch[i] = dem_patch
    
    # Normalisation
    for c in range(14):
        mean, std = img_14ch[c].mean(), img_14ch[c].std()
        if std > 0:
            img_14ch[c] = (img_14ch[c] - mean) / std
    
    print(f"   Stack shape: {img_14ch.shape}")
    
    # 3. Sauvegarder au format h5 (comme Landslide4Sense)
    print("\n💾 Sauvegarde...")
    output_dir = "data/bologhine_for_binome"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "bologhine.h5")
    with h5py.File(output_path, 'w') as hf:
        hf.create_dataset('img', data=img_14ch.transpose(1, 2, 0))
    
    print(f"   ✅ Sauvegardé: {output_path}")
    
    return img_14ch

if __name__ == "__main__":
    prepare_algiers_for_binome()