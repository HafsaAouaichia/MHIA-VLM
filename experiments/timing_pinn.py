"""Temps des deux PINN (inference) et de la recherche du centroide terrestre / DEM (pinn_runner.py). Depuis la racine :
python timing_pinn.py
Utilise les classes et checkpoints de src/models/loaders.py (sans streamlit). Affiche aussi l'architecture reelle des checkpoints.
Le raster synthetique a la taille de la scene de Sidi Yahia (4442 x 3583)."""
import sys, os, json, time, types
sys.path.insert(0, ".")
import numpy as np, torch
try:
    import rasterio
except Exception:                                    # rasterio bloque sur cette machine : remplacement minimal de transform.xy
    r = types.ModuleType("rasterio")
    r.transform = types.SimpleNamespace(xy=lambda t, row, col: (t[2] + (col + .5) * t[0], t[5] + (row + .5) * t[4]))
    sys.modules["rasterio"] = r
from affine import Affine
from src.pipeline.pinn_runner import _get_terrestrial_centroid, _get_valid_dem_near
DEV = torch.device("cuda")
def timed(fn, n=5):
    fn(); ts = []
    for _ in range(n):
        if DEV.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if DEV.type == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))
res = {}

def load(cls, kw, cks):
    m = cls(**kw).to(DEV)
    for c in cks:
        if os.path.exists(c):
            sd = torch.load(c, map_location=DEV, weights_only=False); m.load_state_dict(sd); print("checkpoint :", c); break
    else: print("CHECKPOINT ABSENT", cks)
    n = sum(p.numel() for p in m.parameters()); print("  parametres :", n, "|", [tuple(v.shape) for k, v in m.state_dict().items() if k.endswith("weight")][:12]); return m.eval(), n

from src.pinns.shallow_water_pinn_alg import ShallowWaterPINN
from src.pinns.Thermo_Poro_Mécanique_pinn_alg import LandslidePINN
mf, nf = load(ShallowWaterPINN, dict(hidden=96, layers=5), ["checkpoints/pinn_shallow_water_2d.pt"])
ml, nl = load(LandslidePINN, dict(hidden=128, layers=6), ["checkpoints/pinn_landslide_algiers_v2.pt", "checkpoints/pinn_landslide_algiers.pt"])
res["pinn_flood_params"], res["pinn_land_params"] = nf, nl

x0, y0 = 500000.0, 4080000.0
xs = torch.linspace(x0 - 1000, x0 + 1000, 20, device=DEV); X, Y = torch.meshgrid(xs, xs, indexing="ij")
xg, yg = X.reshape(-1, 1), Y.reshape(-1, 1); tg = torch.full_like(xg, 1800.0)
def f_flood():
    with torch.no_grad(): return mf(xg, yg, tg)
xt, yt, tt = (torch.tensor([[v]], device=DEV) for v in (x0, y0, 3600.0))
def f_land():
    with torch.no_grad(): return ml(xt, yt, tt)
res["pinn_flood_forward_ms"] = round(1000 * timed(f_flood, 20), 2); res["pinn_land_forward_ms"] = round(1000 * timed(f_land, 20), 2)
print("PINN flood (400 points) : %.2f ms | PINN landslide (1 point) : %.2f ms" % (res["pinn_flood_forward_ms"], res["pinn_land_forward_ms"]))

H, W = 4442, 3583; T = Affine(10.0, 0.0, 400000.0, 0.0, -10.0, 4100000.0)   # comme un vrai transform rasterio
rr, cc = np.mgrid[0:H, 0:W]
prob = np.exp(-(((rr - 2200) / 300.0) ** 2 + ((cc - 2000) / 300.0) ** 2)).astype(np.float32)
dem_land = np.full((H, W), 50.0, np.float32)
dem_sea = dem_land.copy(); dem_sea[:, :2100] = 0.0            # centroide (colonne ~2000) en mer -> recherche du pixel terrestre (EDT)
import io, contextlib
def quiet(fn):
    def g():
        with contextlib.redirect_stdout(io.StringIO()): return fn()
    return g
res["centroid_land_s"] = round(timed(quiet(lambda: _get_terrestrial_centroid(prob, dem_land, T, 32631, 0.5, 5)), 3), 2)
res["centroid_sea_edt_s"] = round(timed(quiet(lambda: _get_terrestrial_centroid(prob, dem_sea, T, 32631, 0.5, 5)), 3), 2)
res["valid_dem_near_edt_s"] = round(timed(quiet(lambda: _get_valid_dem_near(dem_sea, 400000 + 10 * 2000, 4100000 - 10 * 2200, T)), 3), 2)
print("centroide (terre) %.2f s | centroide en mer (EDT) %.2f s | DEM valide le plus proche (EDT) %.2f s" % (res["centroid_land_s"], res["centroid_sea_edt_s"], res["valid_dem_near_edt_s"]))
os.makedirs("outputs/results", exist_ok=True); json.dump(res, open("outputs/results/timing_pinn.json", "w"), indent=2); print(json.dumps(res, indent=2))