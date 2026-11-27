# crop_land_to_bolivhine.py
"""
Recadre les données land originales sur la zone Bolivhine
Utilise les fichiers existants dans MHIA_Algiers_November/
"""

import os
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from pathlib import Path

# Chemins
INPUT_DIR = "data/MHIA_Algiers_November"
OUTPUT_DIR = "data/MHIA_Algiers_November_bolivhine"

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fichiers à recadrer
FILES = [
    "algiers_nov_s2_post.tif",
    "algiers_nov_s1_post.tif",
    "algiers_nov_s1_pre.tif",
    "algiers_nov_dem.tif",
]

# Zone Bolivhine en UTM (approximatif)
# Bolivhine bounds: lon [2.96, 3.06], lat [36.77, 36.84]
X_MIN, X_MAX = 496000, 508000
Y_MIN, Y_MAX = 4068000, 4080000


def get_utm_bounds(raster_path):
    """Convertit les bounds WGS84 en UTM approximatif"""
    with rasterio.open(raster_path) as src:
        bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
        return bounds


def crop_raster(input_path, output_path, x_min, x_max, y_min, y_max):
    """Recadre un raster sur une bbox UTM"""
    
    with rasterio.open(input_path) as src:
        # Calculer les pixels correspondant à la bbox
        col_min = int((x_min - src.transform.c) / src.transform.a)
        col_max = int((x_max - src.transform.c) / src.transform.a)
        row_min = int((src.transform.f - y_max) / abs(src.transform.e))
        row_max = int((src.transform.f - y_min) / abs(src.transform.e))
        
        # S'assurer que les indices sont dans les limites
        col_min = max(0, col_min)
        col_max = min(src.width, col_max)
        row_min = max(0, row_min)
        row_max = min(src.height, row_max)
        
        print(f"   {os.path.basename(input_path)}:")
        print(f"      Original: {src.width}x{src.height}")
        print(f"      Window: cols [{col_min}:{col_max}], rows [{row_min}:{row_max}]")
        print(f"      Taille: {col_max-col_min}x{row_max-row_min}")
        
        # Lire la sous-fenêtre
        window = Window(col_min, row_min, col_max - col_min, row_max - row_min)
        data = src.read(window=window)
        transform = src.window_transform(window)
        
        # Sauvegarder
        profile = src.profile.copy()
        profile.update({
            'height': data.shape[1],
            'width': data.shape[2],
            'transform': transform
        })
        
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data)
        
        return data.shape


def main():
    print("=" * 70)
    print("📁 RECADRAGE LAND → BOLIVHINE")
    print("=" * 70)
    
    print(f"\n📂 Source: {INPUT_DIR}")
    print(f"📂 Destination: {OUTPUT_DIR}")
    print(f"\n📐 Zone Bolivhine:")
    print(f"   X: [{X_MIN}, {X_MAX}]")
    print(f"   Y: [{Y_MIN}, {Y_MAX}]")
    
    print("\n🔄 Recadrage des fichiers...")
    print("-" * 40)
    
    for f in FILES:
        input_path = os.path.join(INPUT_DIR, f)
        if not os.path.exists(input_path):
            print(f"   ⚠️ {f} non trouvé, ignoré")
            continue
        
        output_path = os.path.join(OUTPUT_DIR, f)
        try:
            shape = crop_raster(input_path, output_path, X_MIN, X_MAX, Y_MIN, Y_MAX)
            print(f"   ✅ {f} → {shape}")
        except Exception as e:
            print(f"   ❌ Erreur {f}: {e}")
    
    # Vérifier le résultat
    print("\n📊 Vérification du recadrage:")
    print("-" * 40)
    
    for f in FILES:
        output_path = os.path.join(OUTPUT_DIR, f)
        if os.path.exists(output_path):
            with rasterio.open(output_path) as src:
                bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
                print(f"   {f}:")
                print(f"      Shape: {src.shape}")
                print(f"      lon: [{bounds[0]:.4f}, {bounds[2]:.4f}]")
                print(f"      lat: [{bounds[1]:.4f}, {bounds[3]:.4f}]")
    
    print("\n" + "=" * 70)
    print("✅ RECADRAGE TERMINÉ")
    print("=" * 70)


if __name__ == "__main__":
    main()