"""
Évaluation des règles terrain de l'arbitre (étapes 1-2) avec des étiquettes réelles.

Question : si les deux détecteurs étaient parfaits et se chevauchaient, la règle de pente de
l'arbitre (slope > 15 deg -> landslide ; slope < 5 deg et TWI > 7 -> flood ; sinon ambigu)
sépare-t-elle correctement les deux aléas ?

  - pixels "glissement" réels : masques de Landslide4Sense (canal pente fourni, en degrés)
  - pixels "inondation" réels : étiquettes manuelles Sen1Floods11 (test split),
    pente calculée depuis le MNT Copernicus GLO-30 via Google Earth Engine

Lancer depuis la racine du projet :   python eval_arbiter_terrain.py
Sorties : outputs/arbiter_terrain_eval.json, outputs/arbiter_terrain_eval.txt,
          outputs/arbiter_slope_distribution.pdf
"""
import csv, io, json, os, sys, zipfile
import numpy as np
try:                      # rasterio doit être importé AVANT earthengine (conflit de DLL sous Windows)
    import rasterio
except Exception as _e:
    rasterio = None
    print("rasterio indisponible (", str(_e)[:90], ") -> repli sur tifffile")

# ----------------------------- chemins ---------------------------------------
S11 = "data/sen1floods11/sen1floods11/v1.1"
SPLIT = f"{S11}/splits/flood_handlabeled/flood_test_data.csv"
S1_DIR = f"{S11}/data/flood_events/HandLabeled/S1Hand"
LAB_DIR = f"{S11}/data/flood_events/HandLabeled/LabelHand"
EE_PROJECT = "pfe2026-485013"

SLOPE_LAND_MIN = 15.0   # règle 1 de l'arbitre : slope > 15 -> landslide
SLOPE_FLOOD_MAX = 5.0   # règle 2 : slope < 5 (et TWI > 7, redondant avec la pente) -> flood
MAX_PX_PER_UNIT = 5000  # pixels échantillonnés par patch / tuile
RNG = np.random.default_rng(42)
OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)


# ----------------------------- 1. glissements (L4S) --------------------------
L4S_ROOTS = ["data/landslide4sense", "data/L4S", "data/landslide4sense - Copy"]


def find_l4s_raw():
    """Fichiers h5 d'origine (image_XXXX.h5 + mask_XXXX.h5)."""
    pairs = []
    for root in L4S_ROOTS:
        for dp, dn, fn in os.walk(root):
            for f in sorted(fn):
                if f.lower().startswith("image") and f.lower().endswith(".h5"):
                    img = os.path.join(dp, f)
                    cands = [os.path.join(dp.replace("img", "mask"), f.replace("image", "mask")),
                             os.path.join(dp.replace("img", "masks"), f.replace("image", "mask"))]
                    m = next((c for c in cands if os.path.exists(c)), None)
                    if m: pairs.append((img, m))
    return pairs


def _datasets(h):
    out = []
    def visit(name, obj):
        if hasattr(obj, "shape") and hasattr(obj, "dtype"): out.append((name, obj))
    h.visititems(visit)
    return out


def rd(path, key_pref):
    """Lit le jeu de données 'key_pref' s'il existe, sinon le plus gros jeu du fichier. None si vide/illisible."""
    import h5py
    try:
        with h5py.File(path, "r") as f:
            ds = _datasets(f)
            if not ds:
                return None
            pick = next((o for n, o in ds if n.split("/")[-1] == key_pref), None)
            if pick is None:
                pick = max(ds, key=lambda t: int(np.prod(t[1].shape)))[1]
            return np.array(pick)
    except Exception:
        return None


def describe(path):
    import h5py
    try:
        sz = os.path.getsize(path)
        with h5py.File(path, "r") as f:
            return f"{path} | {sz} octets | jeux: " + ", ".join(f"{n}{tuple(o.shape)}" for n, o in _datasets(f)) + f" | clés racine: {list(f.keys())}"
    except Exception as e:
        return f"{path} | illisible: {str(e)[:80]}"


def l4s_slopes():
    pairs = find_l4s_raw()
    log("L4S: fichiers h5 d'origine trouvés:", len(pairs))
    if not pairs:
        log("Aucun fichier image_*.h5 / mask_*.h5 trouvé dans", L4S_ROOTS)
        for root in L4S_ROOTS:
            if os.path.exists(root):
                log("contenu de", root, ":", sorted(os.listdir(root))[:15])
        return None
    for ip, mp in pairs[:3]:
        log("image:", describe(ip)); log("masque:", describe(mp))
    good = []
    for ip, mp in pairs:
        x = rd(ip, "img"); m = rd(mp, "mask")
        if x is not None and m is not None and x.ndim == 3:
            good.append((ip, mp))
        if len(good) >= 100: break
    log("fichiers lisibles parmi les premiers testés:", len(good))
    if not good:
        log("Aucun fichier h5 lisible avec un tableau 3D : envoyer les lignes 'image:' / 'masque:' ci-dessus.")
        return None
    x0 = rd(good[0][0], "img"); log("forme d'un patch brut:", x0.shape)
    C = x0.shape[-1] if x0.shape[-1] <= 32 else x0.shape[0]
    first = np.stack([rd(p[0], "img") for p in good]).astype("float64")
    first = first if first.shape[-1] == C else np.moveaxis(first, 1, -1)
    stats = [(c, float(first[..., c].min()), float(first[..., c].max()), float(first[..., c].mean())) for c in range(C)]
    for c, mn, mx, me in stats:
        log(f"  canal {c:2d}: min {mn:10.3f} max {mx:10.3f} mean {me:10.3f}")
    # Selon la documentation officielle de Landslide4Sense, la bande 13 (indice 12) est la pente.
    # On n'accepte ce canal que s'il ressemble à des degrés (moyenne >= 3, maximum entre 25 et 90).
    c12 = stats[12] if C > 12 else None
    plausible = c12 is not None and c12[3] >= 3 and 25 <= c12[2] <= 90
    log("canal 12 (bande 13, pente selon la doc officielle): moyenne %.2f, max %.2f -> %s" % (
        c12[3], c12[2], "plausible en degrés" if plausible else "PAS en degrés (valeurs rééchelonnées)"))
    if not plausible:
        log("La pente de ces fichiers est stockée dans des unités rééchelonnées : impossible de la comparer à 5 et 15 degrés. "
            "Côté glissements : non évalué.")
        return None
    slope_c = 12
    vals, skipped = [], 0
    for ip, mp in pairs:
        x = rd(ip, "img"); m = rd(mp, "mask")
        if x is None or m is None or x.ndim != 3:
            skipped += 1; continue
        m = m.squeeze() > 0
        if not m.any():
            continue
        x = x if x.shape[-1] == C else np.moveaxis(x, 0, -1)
        if x.shape[:2] != m.shape:
            skipped += 1; continue
        s_ = x[..., slope_c][m]
        if len(s_) > MAX_PX_PER_UNIT:
            s_ = RNG.choice(s_, MAX_PX_PER_UNIT, replace=False)
        vals.append(s_.astype("float32"))
    log("patches avec glissement:", len(vals), "| fichiers ignorés:", skipped)
    return np.concatenate(vals) if vals else None


# ----------------------------- 2. inondations (Sen1Floods11 + GLO-30) ---------
def read_label(path):
    """Étiquette Sen1Floods11 + emprise (gauche, bas, droite, haut) en degrés."""
    if rasterio is not None:
        with rasterio.open(path) as r:
            L = r.read(1); b = r.bounds
        return L, (b.left, b.bottom, b.right, b.top)
    import tifffile
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]; L = page.asarray(); tags = page.tags
        scale = tags[33550].value; tie = tags[33922].value
    H, W = L.shape[-2:]
    x0, y0 = tie[3], tie[4]
    return L, (x0, y0 - H * scale[1], x0 + W * scale[0], y0)


def read_tif_bytes(data):
    if rasterio is not None:
        with rasterio.MemoryFile(data) as mf, mf.open() as ds:
            return ds.read(1)
    import tifffile
    return tifffile.imread(io.BytesIO(data))


def flood_slopes():
    import ee
    ee.Initialize(project=EE_PROJECT)
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
    slope = ee.Terrain.slope(dem)
    tiles = []
    with open(SPLIT, newline="") as f:
        for row in csv.reader(f):
            if row: tiles.append(row[0].strip())
    log("Sen1Floods11 test tiles:", len(tiles))
    vals, per_tile = [], []
    import urllib.request
    for k, name in enumerate(tiles):
        lab = os.path.join(LAB_DIR, name.replace("S1Hand", "LabelHand"))
        try:
            L, (left, bottom, right, top) = read_label(lab); H, W = L.shape[-2:]
            m = L == 1
            if not m.any():
                continue
            geom = ee.Geometry.Rectangle([left, bottom, right, top], "EPSG:4326", False)
            url = slope.getDownloadURL({"region": geom, "dimensions": f"{W}x{H}", "format": "GEO_TIFF", "crs": "EPSG:4326"})
            data = urllib.request.urlopen(url, timeout=120).read()
            if data[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(data)); data = z.read(z.namelist()[0])
            S = read_tif_bytes(data)
            if S.shape != m.shape:
                H2, W2 = min(S.shape[0], H), min(S.shape[1], W); S = S[:H2, :W2]; m = m[:H2, :W2]
            s_ = S[m & np.isfinite(S)]
            if len(s_) > MAX_PX_PER_UNIT:
                s_ = RNG.choice(s_, MAX_PX_PER_UNIT, replace=False)
            vals.append(s_.astype("float32")); per_tile.append((name, int(m.sum()), float(np.median(s_)) if len(s_) else None))
            if (k + 1) % 10 == 0: log(f"  {k+1}/{len(tiles)} tuiles traitées")
        except Exception as e:
            log("  tuile ignorée", name, str(e)[:120])
    return (np.concatenate(vals) if vals else None), per_tile


# ----------------------------- 3. règle de l'arbitre -------------------------
def decide(slope):
    d = np.full(slope.shape, "ambiguous", dtype=object)
    d[slope > SLOPE_LAND_MIN] = "landslide"
    d[slope < SLOPE_FLOOD_MAX] = "flood"
    return d


def summarize(name, s, true_label):
    d = decide(s); n = len(s)
    res = {k: float((d == k).mean()) for k in ("landslide", "flood", "ambiguous")}
    res["n_pixels"] = int(n); res["median_slope_deg"] = float(np.median(s))
    res["p10_p90"] = [float(np.percentile(s, 10)), float(np.percentile(s, 90))]
    res["correct"] = res[true_label]; res["wrong"] = res["flood" if true_label == "landslide" else "landslide"]
    log(f"\n{name}: {n} pixels, pente médiane {res['median_slope_deg']:.1f} deg (P10-P90: {res['p10_p90'][0]:.1f}-{res['p10_p90'][1]:.1f})")
    log(f"  règle -> landslide {res['landslide']*100:5.1f} %  | flood {res['flood']*100:5.1f} %  | ambigu {res['ambiguous']*100:5.1f} %")
    log(f"  bien classés {res['correct']*100:.1f} %, mal classés {res['wrong']*100:.1f} %, ambigus {res['ambiguous']*100:.1f} %")
    return res


def main():
    results = {}
    ls = l4s_slopes()
    fl, per_tile = flood_slopes()
    if ls is not None:
        results["landslide_pixels_L4S"] = summarize("Pixels de glissement (Landslide4Sense)", ls, "landslide")
    if fl is not None:
        results["flood_pixels_Sen1Floods11"] = summarize("Pixels d'inondation (Sen1Floods11, test, pente GLO-30)", fl, "flood")
    if ls is not None and fl is not None:
        n_l, n_f = len(ls), len(fl)
        # classe équilibrée : poids égal aux deux aléas
        acc = 0.5 * results["landslide_pixels_L4S"]["correct"] + 0.5 * results["flood_pixels_Sen1Floods11"]["correct"]
        err = 0.5 * results["landslide_pixels_L4S"]["wrong"] + 0.5 * results["flood_pixels_Sen1Floods11"]["wrong"]
        amb = 0.5 * results["landslide_pixels_L4S"]["ambiguous"] + 0.5 * results["flood_pixels_Sen1Floods11"]["ambiguous"]
        results["balanced"] = {"correct": acc, "wrong": err, "ambiguous": amb}
        log(f"\nBilan (les deux aléas à poids égal): correct {acc*100:.1f} %, faux {err*100:.1f} %, ambigu {amb*100:.1f} %")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            bins = np.linspace(0, 60, 61)
            ax.hist(np.clip(fl, 0, 60), bins=bins, density=True, alpha=0.6, label="Flood pixels (Sen1Floods11)")
            ax.hist(np.clip(ls, 0, 60), bins=bins, density=True, alpha=0.6, label="Landslide pixels (Landslide4Sense)")
            ax.axvline(SLOPE_FLOOD_MAX, color="k", ls="--", lw=1); ax.axvline(SLOPE_LAND_MIN, color="k", ls="--", lw=1)
            ax.set_xlabel("Slope (degrees)"); ax.set_ylabel("Density"); ax.legend(fontsize=8, frameon=False)
            ax.text(SLOPE_FLOOD_MAX + 0.3, ax.get_ylim()[1] * 0.9, "flood rule", fontsize=7)
            ax.text(SLOPE_LAND_MIN + 0.3, ax.get_ylim()[1] * 0.9, "landslide rule", fontsize=7)
            fig.tight_layout(); os.makedirs("outputs", exist_ok=True); fig.savefig("outputs/arbiter_slope_distribution.pdf")
            log("figure: outputs/arbiter_slope_distribution.pdf")
        except Exception as e:
            log("figure non produite:", e)
    os.makedirs("outputs", exist_ok=True)
    json.dump(results, open("outputs/arbiter_terrain_eval.json", "w"), indent=2)
    open("outputs/arbiter_terrain_eval.txt", "w", encoding="utf-8").write("\n".join(OUT))
    log("\nrésultats: outputs/arbiter_terrain_eval.json / .txt")


if __name__ == "__main__":
    sys.exit(main())