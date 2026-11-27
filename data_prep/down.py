# down.py
"""
Téléchargement du raster pour le cas 'land' (Bolivhine Nov 2021)
avec la bonne bbox couvrant tout le Grand Alger
"""

import ee
import json

# Initialiser Earth Engine
try:
    ee.Initialize(project='pfe2026-485013')
    print("✅ Earth Engine initialisé")
except Exception as e:
    print(f"❌ Erreur d'initialisation: {e}")
    print("Vérifiez que vous êtes authentifié avec 'earthengine authenticate'")
    exit(1)

# ── 1. Définir la zone d'étude ──────────────────────────────────────────────
# Bbox correcte pour couvrir tout le Grand Alger
# Similaire à l'export utilisé pour le cas 'flood'
AOI = ee.Geometry.Rectangle([2.50, 36.50, 3.40, 36.95])

print(f"📐 Zone d'étude:")
print(f"   lon: [2.50°, 3.40°]")
print(f"   lat: [36.50°, 36.95°]")

# ── 2. Charger les données Sentinel-2 ──────────────────────────────────────
# Pour le cas 'land' (Novembre 2021)
START_DATE = '2021-11-01'
END_DATE = '2021-11-30'

print(f"\n📅 Période: {START_DATE} → {END_DATE}")

# Charger la collection Sentinel-2
collection = (
    ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterBounds(AOI)
    .filterDate(START_DATE, END_DATE)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
)

print(f"🛰️  Images disponibles: {collection.size().getInfo()}")

if collection.size().getInfo() == 0:
    print("❌ Aucune image trouvée pour cette période")
    exit(1)

# Créer une mosaïque médiane pour réduire le bruit
image = collection.median().clip(AOI)

# ── 3. Vérifier les bandes disponibles ─────────────────────────────────────
bands = image.bandNames().getInfo()
print(f"\n📊 Bandes disponibles: {len(bands)}")
print(f"   {', '.join(bands[:10])}...")

# ── 4. Exporter ─────────────────────────────────────────────────────────────
description = 'algiers_land_full_nov2021'
folder = 'MHIA_Algiers'

print(f"\n📤 Export en cours...")
print(f"   Description: {description}")
print(f"   Dossier: {folder}")
print(f"   Résolution: 10m")
print(f"   CRS: EPSG:32631")

# Exporter l'image complète (toutes les bandes)
task = ee.batch.Export.image.toDrive(
    image=image,
    description=description,
    folder=folder,
    region=AOI,
    scale=10,  # Sentinel-2 résolution native
    crs='EPSG:32631',  # UTM zone 31N — Alger
    maxPixels=1e10,
    fileFormat='GeoTIFF',
)

# Démarrer la tâche
task.start()

# Afficher le statut
print(f"\n✅ Tâche démarrée!")
print(f"   ID: {task.id}")
print(f"   Statut: {task.status()}")

# ── 5. Surveiller le téléchargement ────────────────────────────────────────
print("\n📊 Suivi du téléchargement (Ctrl+C pour arrêter):")

import time
try:
    while True:
        status = task.status()
        state = status.get('state', 'UNKNOWN')
        if state == 'COMPLETED':
            print(f"\n✅ Téléchargement terminé!")
            print(f"   Fichier: {description}.tif")
            print(f"   Emplacement: Google Drive → {folder}/")
            break
        elif state == 'FAILED':
            print(f"\n❌ Erreur: {status.get('error_message', 'Inconnue')}")
            break
        elif state == 'CANCELLED':
            print(f"\n⏹️  Tâche annulée")
            break
        else:
            print(f"   Statut: {state}...", end='\r')
            time.sleep(10)
except KeyboardInterrupt:
    print(f"\n⏹️  Surveillance arrêtée. Vérifiez sur https://code.earthengine.google.com/tasks")