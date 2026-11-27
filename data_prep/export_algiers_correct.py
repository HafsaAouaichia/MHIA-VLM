import ee
ee.Initialize(project='pfe2026-485013')

AOI = ee.Geometry.Rectangle([2.9, 36.5, 3.3, 36.9])
CRS = 'EPSG:32631'
FOLDER = 'MHIA_Algiers_Correct'

def s1_composite(start, end):
    return (ee.ImageCollection('COPERNICUS/S1_GRD')
            .filterBounds(AOI)
            .filterDate(start, end)
            .filter(ee.Filter.eq('instrumentMode', 'IW'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
            .select(['VV', 'VH'])
            .mean()
            .clip(AOI))

def s2_composite(start, end):
    return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(AOI)
            .filterDate(start, end)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
            .select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
            .median()
            .clip(AOI))

# Post-event : couvre l'inondation du 23 octobre
s1_post = s1_composite('2021-10-24', '2021-11-02')
s2_post = s2_composite('2021-10-24', '2021-10-31')

# Pre-event : inchangé
s1_pre = s1_composite('2021-09-25', '2021-10-09')
s2_pre = s2_composite('2021-09-25', '2021-10-09')

# DEM
dem = (ee.ImageCollection('COPERNICUS/DEM/GLO30')
       .select('DEM')
       .mosaic()
       .clip(AOI))

exports = [
    (s1_pre,  'algiers_s1_pre_correct',  ['VV', 'VH'], 10),
    (s1_post, 'algiers_s1_post_correct', ['VV', 'VH'], 10),
    (s2_pre,  'algiers_s2_pre_correct',  ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'], 10),
    (s2_post, 'algiers_s2_post_correct', ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'], 10),
    (dem,     'algiers_dem_correct',     ['DEM'], 30),
]

for img, name, bands, scale in exports:
    task = ee.batch.Export.image.toDrive(
        image=img.select(bands).toFloat(),
        description=name,
        folder=FOLDER,
        fileNamePrefix=name,
        region=AOI,
        scale=scale,
        crs=CRS,
        maxPixels=1e10,
        fileFormat='GeoTIFF',
    )
    task.start()
    print(f'✅ Export lancé : {name}')

print('\nSuivi : https://code.earthengine.google.com/tasks')