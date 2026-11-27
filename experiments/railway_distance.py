import glob, json, urllib.request, urllib.parse
import numpy as np, rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from pyproj import Transformer
from shapely.geometry import LineString
from scipy import ndimage as ndi

TIF = "data/soukahras/soukahras_s1_post.tif"
PROB = glob.glob("outputs/cases_v3/Souk*Ahras*prob.npy")[0]
THR, MINSIZE = 0.35, 200

with rasterio.open(TIF) as src:
    T, crs, H, W = src.transform, src.crs, src.height, src.width
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *src.bounds)
px = abs(T.a)
print("CRS", crs, "pixel", px, "m, scene", H, W)

prob = np.load(PROB).astype(np.float32)
prob = np.squeeze(prob)
print("prob", prob.shape)
assert prob.shape == (H, W), "la carte de proba n'a pas la taille de la scene"

mask = prob > THR
lab, n = ndi.label(mask)
sizes = ndi.sum(mask, lab, range(1, n + 1))
keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= MINSIZE])
print("pixels detectes (>=200 px):", int(keep.sum()))

q = f'[out:json][timeout:90];way["railway"="rail"]({south},{west},{north},{east});out geom;'
import time
MIRRORS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter",
           "https://overpass.private.coffee/api/interpreter",
           "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
data = None
for attempt in range(3):
    for url in MIRRORS:
        try:
            req = urllib.request.Request(url,
                data=urllib.parse.urlencode({"data": q}).encode(),
                headers={"User-Agent": "mhia-vlm-research/1.0 (h.aouaichia@esi-sba.dz)", "Accept": "*/*"})
            data = json.load(urllib.request.urlopen(req, timeout=150))
            print("OK via", url)
            break
        except Exception as e:
            print("echec", url, e)
    if data is not None:
        break
    time.sleep(20)
assert data is not None, "tous les serveurs Overpass ont echoue, reessaie plus tard"
json.dump(data, open("outputs/cases_v3/souk_railway_osm.json", "w"))
tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
lines = []
for el in data["elements"]:
    g = el.get("geometry")
    if g and len(g) > 1:
        xs, ys = tr.transform([p["lon"] for p in g], [p["lat"] for p in g])
        lines.append(LineString(list(zip(xs, ys))))
print("troncons de voie ferree:", len(lines))
assert lines, "aucune voie trouvee dans OSM"

rail = rasterize([(l, 1) for l in lines], out_shape=(H, W), transform=T, all_touched=True).astype(bool)
dist = ndi.distance_transform_edt(~rail) * px

for d in (100, 250, 500):
    near = dist <= d
    print(f"<= {d} m : detections {keep[near].sum()/max(keep.sum(),1)*100:.1f} %  | toute la scene {near.mean()*100:.1f} %")
print("distance mediane des pixels detectes (m):", float(np.median(dist[keep])))