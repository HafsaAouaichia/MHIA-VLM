# redownload_sidi_yahia_v3.py
# Sidi Yahia / La Concorde (Bir Mourad Rais, Alger) - glissement du 14 aout 2017
# Fenetres qui ENCADRENT l'evenement : pre avant le 14 aout, post apres.
import ee
ee.Initialize(project='pfe2026-485013')

AOI = ee.Geometry.Rectangle([2.9, 36.5, 3.3, 36.9])
PRE_START,  PRE_END  = '2017-06-15', '2017-08-13'
POST_START, POST_END = '2017-08-15', '2017-09-30'

def get_s1(start, end):
    col = (ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(AOI).filterDate(start, end)
        .filter(ee.Filter.eq('instrumentMode', 'IW'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
        .select(['VV', 'VH']))
    print('S1', start, end, 'scenes:', col.size().getInfo())
    return col.mean().clip(AOI)

def get_s2(start, end, cloud_pct=30):
    bands = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
    for name in ['COPERNICUS/S2_SR_HARMONIZED', 'COPERNICUS/S2_HARMONIZED']:
        col = (ee.ImageCollection(name).filterBounds(AOI).filterDate(start, end)
               .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_pct)))
        n = col.size().getInfo()
        print('S2', name, start, end, 'scenes:', n)
        if n > 0:
            return col.select(bands).median().divide(10000).clip(AOI)
    raise RuntimeError('Aucune scene Sentinel-2 pour ' + start + ' - ' + end)

s1_pre,  s1_post = get_s1(PRE_START, PRE_END),  get_s1(POST_START, POST_END)
s2_pre,  s2_post = get_s2(PRE_START, PRE_END),  get_s2(POST_START, POST_END, 50)
dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(AOI).select('DEM').mosaic().clip(AOI)

def export(img, name):
    ee.batch.Export.image.toDrive(image=img.toFloat(), description=name, folder='MHIA_SidiYahia_v3',
        fileNamePrefix=name, region=AOI, scale=10, crs='EPSG:32631', maxPixels=1e10, fileFormat='GeoTIFF').start()
    print('Export lance :', name)

for img, name in [(s1_pre, 'sidi_yahia_2017_v3_s1_pre'), (s1_post, 'sidi_yahia_2017_v3_s1_post'),
                  (s2_pre, 'sidi_yahia_2017_v3_s2_pre'), (s2_post, 'sidi_yahia_2017_v3_s2_post'),
                  (dem, 'sidi_yahia_2017_v3_dem')]:
    export(img, name)
print('Suivi : https://code.earthengine.google.com/ -> Tasks ; puis telecharger dans data/SIDIYAHIA_v3/')
