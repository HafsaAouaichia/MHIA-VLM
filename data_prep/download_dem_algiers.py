# download_dem_fixed.py
import ee
ee.Initialize(project='pfe2026-485013')

# Zone Algiers
AOI = ee.Geometry.Rectangle([2.80, 36.50, 3.30, 36.95])

# DEM Copernicus GLO-30 (résolution native 30m)
dem = (ee.ImageCollection('COPERNICUS/DEM/GLO30')
    .filterBounds(AOI)
    .select('DEM')
    .mosaic()
    .clip(AOI)
    .unmask(-9999))  # ← Remplacer les NaN par -9999

task = ee.batch.Export.image.toDrive(
    image=dem.toFloat(),
    description='algiers_dem_copernicus_30m',
    folder='MHIA_Algiers',
    fileNamePrefix='algiers_dem_copernicus_30m',
    region=AOI,
    scale=30,  # ← Résolution 30m
    crs='EPSG:32631',
    maxPixels=1e10,
)
task.start()
print('✅ Export lancé : algiers_dem_copernicus_30m')