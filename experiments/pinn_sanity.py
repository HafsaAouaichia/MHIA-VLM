"""
pinn_sanity.py : verifie si les deux PINN deployes produisent une information qui depend du lieu.
Lancer depuis la racine du projet :  python pinn_sanity.py
Ecrit outputs/results/pinn_sanity.json et affiche un resume.
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, ".")
from src.pinns.shallow_water_pinn_alg import ShallowWaterPINN
from src.pinns.Thermo_Poro_Mécanique_pinn_alg import LandslidePINN

dev = "cpu"
mf = ShallowWaterPINN(hidden=96, layers=5)
mf.load_state_dict(torch.load("checkpoints/pinn_shallow_water_2d.pt", map_location=dev, weights_only=False)); mf.eval()
ml = LandslidePINN(hidden=128, layers=6)
for ck in ["checkpoints/pinn_landslide_algiers_v2.pt", "checkpoints/pinn_landslide_algiers.pt"]:
    if os.path.exists(ck):
        ml.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)); ml.eval(); print("landslide ckpt:", ck); break

def T(a): return torch.tensor(np.asarray(a, dtype=np.float32)).reshape(-1, 1)
res = {}

# ---------- inondation ----------
def flood_h(xs, ys, t=1800.0):
    with torch.no_grad():
        h, u, v = mf(T(xs), T(ys), T(np.full(len(xs), t)))
    return h.numpy().ravel()

g = np.linspace(0, 30000, 40)
X, Y = np.meshgrid(g, g); hin = flood_h(X.ravel(), Y.ravel())
res["flood_in_domain_0_30km"] = dict(min=float(hin.min()), max=float(hin.max()), std=float(hin.std()))
pts = {"Sidi Yahia (UTM31)": (500000, 4066000), "Alger (UTM31)": (530000, 4070000),
       "Souk Ahras (UTM32)": (387785, 4028775), "point fictif ancien defaut": (500000, 4080000),
       "Bolivie-like (0..1e7)": (200000, 8000000)}
res["flood_at_scene_coordinates"] = {}
for k, (x, y) in pts.items():
    gx = np.linspace(x - 1000, x + 1000, 20); gy = np.linspace(y - 1000, y + 1000, 20)
    GX, GY = np.meshgrid(gx, gy); h = flood_h(GX.ravel(), GY.ravel())
    res["flood_at_scene_coordinates"][k] = dict(h_max=float(h.max()), h_min=float(h.min()))

# ---------- glissement ----------
def land(xs, ys, t=3600.0):
    with torch.no_grad():
        p, u, w, FS = ml(T(xs), T(ys), T(np.full(len(xs), t)))
    return p.numpy().ravel(), FS.numpy().ravel()

res["landslide_at_scene_coordinates"] = {}
for k, (x, y) in pts.items():
    p, fs = land(np.array([x]), np.array([y])); res["landslide_at_scene_coordinates"][k] = dict(FS=float(fs[0]), p_kpa=float(p[0] / 1000))

# comparaison a la formule fermee dans le domaine d'entrainement (MNT d'Alger)
try:
    import rasterio
    from scipy.ndimage import zoom
    with rasterio.open("data/MHIA_Algiers/algiers_dem.tif") as s:
        dem = s.read(1).astype(np.float32); b = s.bounds; pix = abs(s.transform.a)
    dem = np.nan_to_num(dem, nan=0.0)
    d10 = zoom(dem, 1 / 10, order=1)
    gx, gy = np.gradient(d10, 10, axis=1), np.gradient(d10, 10, axis=0)           # comme a l'entrainement
    slope_train = np.degrees(np.arctan(np.hypot(gx, gy)))
    gx2, gy2 = np.gradient(d10, pix * 10, axis=1), np.gradient(d10, pix * 10, axis=0)  # espacement reel
    slope_true = np.degrees(np.arctan(np.hypot(gx2, gy2)))
    ny, nx = d10.shape
    rng = np.random.default_rng(0)
    ii, jj = rng.integers(0, ny, 5000), rng.integers(0, nx, 5000)
    xs = b.left + (b.right - b.left) * jj / (nx - 1); ys = b.top - (b.top - b.bottom) * ii / (ny - 1)
    p, fs = land(xs, ys)
    def fs_closed(alpha_deg, p_pa):
        a = np.deg2rad(np.clip(alpha_deg, 1, 60)); rho, g_, H, c, phi = 2000, 9.81, 8.0, 8000, np.deg2rad(25)
        sn = rho * g_ * H * np.cos(a); tau = rho * g_ * H * np.sin(a) + 1e-6
        return np.clip((c + (sn - p_pa) * np.tan(phi)) / tau, 0.5, 3.0)
    from scipy.stats import spearmanr
    for name, sl in [("pente_entrainement", slope_train), ("pente_reelle", slope_true)]:
        fc = fs_closed(sl[ii, jj], p)
        res[f"landslide_vs_closed_form_{name}"] = dict(
            slope_median_deg=float(np.median(sl[ii, jj])), FS_net_min=float(fs.min()), FS_net_max=float(fs.max()),
            FS_closed_min=float(fc.min()), FS_closed_max=float(fc.max()),
            spearman=float(spearmanr(fs, fc)[0]), mae=float(np.mean(np.abs(fs - fc))))
except Exception as e:
    res["landslide_vs_closed_form_error"] = str(e)

os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/pinn_sanity.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
