# download_souk_ahras_data.py
# Téléchargement S1+S2 (pré/post) + DEM pour le glissement ferroviaire
# de Souk Ahras, 4 septembre 2021 (cf. Rebouh et al. 2025, Sci Rep)

import ee
ee.Initialize(project='pfe2026-485013')  # gardez votre project ID existant

# Zone d'étude — tronçon ferroviaire Bouchegouf -> Souk Ahras
# (relief montagneux, marnes/argiles, zone du glissement documenté)
AOI = ee.Geometry.Rectangle([7.60, 36.20, 8.00, 36.50])

# Dates encadrant l'événement du 4 septembre 2021
PRE_START  = '2021-08-15'
PRE_END    = '2021-08-31'
POST_START = '2021-09-05'
POST_END   = '2021-09-20'

# ── Sentinel-1 ───────────────────────────────────────────────────────
s1_pre = (ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(AOI)
    .filterDate(PRE_START, PRE_END)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH'])
    .mean()
    .clip(AOI))

s1_post = (ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(AOI)
    .filterDate(POST_START, POST_END)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH'])
    .mean()
    .clip(AOI))

# ── Sentinel-2 ───────────────────────────────────────────────────────
# Zone montagneuse en septembre -> seuil nuage plus tolérant qu'Algiers
s2_pre = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(AOI)
    .filterDate(PRE_START, PRE_END)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
    .select(['B2','B3','B4','B8','B11','B12'])
    .median()
    .clip(AOI))

s2_post = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(AOI)
    .filterDate(POST_START, POST_END)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 50))
    .select(['B2','B3','B4','B8','B11','B12'])
    .median()
    .clip(AOI))

# ── DEM ──────────────────────────────────────────────────────────────
dem = (ee.ImageCollection('COPERNICUS/DEM/GLO30')
    .filterBounds(AOI)
    .select('DEM')
    .mosaic()
    .clip(AOI))

# ── Export vers Google Drive ────────────────────────────────────────
scale = 10

for name, img in [
    ('soukahras_s1_pre',  s1_pre),
    ('soukahras_s1_post', s1_post),
    ('soukahras_s2_pre',  s2_pre),
    ('soukahras_s2_post', s2_post),
    ('soukahras_dem',     dem),
]:
    task = ee.batch.Export.image.toDrive(
        image=img,
        description=name,
        folder='MHIA_SoukAhras',
        fileNamePrefix=name,
        region=AOI,
        scale=scale,
        crs='EPSG:32632',  # UTM zone 32N (cohérent avec Rebouh et al. 2025)
        maxPixels=1e10,
    )
    task.start()
    print(f'✅ Export lancé : {name}')

print('\nAllez sur https://code.earthengine.google.com/ → Tasks pour suivre les exports')