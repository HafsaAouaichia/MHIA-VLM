"""
Produit data/<scene>/jrc_permanent_water.tif (1 = eau permanente) aligne sur la grille de *_s2_post.tif.
Source : JRC Global Surface Water v1.4, bande seasonality (nombre de mois avec eau ; 12 = eau permanente), 30 m.
Usage : python src/data/make_jrc_water.py
"""
import io, os, urllib.request, tempfile
import numpy as np
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling
import ee

try:
    ee.Initialize()
except Exception:
    ee.Authenticate()
    ee.Initialize()

SCENES = {
    "flood":      "data/MHIA_Algiers/algiers_s2_post.tif",
    "land":       "data/MHIA_Algiers_November_bolivhine/algiers_nov_s2_post.tif",
    "souk_ahras": "data/soukahras/soukahras_s2_post.tif",
    "sidi_yahia": "data/TEST_DATA/birmourad_2021_s2_post.tif",
}
gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").unmask(0)
perm = gsw.gte(12).toByte()

for name, ref in SCENES.items():
    if not os.path.exists(ref):
        print(name, ": reference absente", ref); continue
    with rasterio.open(ref) as src:
        dst_shape, dst_tr, dst_crs = (src.height, src.width), src.transform, src.crs
        w, s_, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    region = ee.Geometry.Rectangle([w, s_, e, n])
    url = perm.getDownloadURL({"region": region, "scale": 30, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    tmp = os.path.join(tempfile.gettempdir(), f"jrc_{name}.tif")
    urllib.request.urlretrieve(url, tmp)
    out = np.zeros(dst_shape, dtype=np.uint8)
    with rasterio.open(tmp) as t:
        reproject(rasterio.band(t, 1), out, src_transform=t.transform, src_crs=t.crs,
                  dst_transform=dst_tr, dst_crs=dst_crs, resampling=Resampling.nearest)
    path = os.path.join(os.path.dirname(ref), "jrc_permanent_water.tif")
    with rasterio.open(path, "w", driver="GTiff", height=dst_shape[0], width=dst_shape[1], count=1,
                       dtype="uint8", crs=dst_crs, transform=dst_tr, compress="lzw") as d:
        d.write(out, 1)
    print(f"{name}: {int(out.sum()):,} pixels d'eau permanente ({out.mean()*100:.2f} %) -> {path}")
