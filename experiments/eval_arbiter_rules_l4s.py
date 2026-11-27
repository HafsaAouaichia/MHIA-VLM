"""
eval_arbiter_rules_l4s.py : que feraient les regles pente (etapes 1-2 de l'arbitre) sur de VRAIS pixels de glissement ?
Lit la pente brute (bande 12 des .h5 Landslide4Sense, en degres) et les masques, dans l'ordre de l4s_patches_v3.npy.
Resultat : part des pixels de glissement / non-glissement par classe de pente (<5, 5-15, >15 deg) et balayage du seuil.
Lancer depuis la racine :  python eval_arbiter_rules_l4s.py
"""
import json, sys
from pathlib import Path
import h5py
import numpy as np
from tqdm import tqdm

ROOT = Path("data/landslide4sense"); OUT = Path("data/l4s_patches")


def mask_of(fp):
    with h5py.File(fp, "r") as f:
        if "mask" in f: m = f["mask"][:]
        elif "label" in f: m = f["label"][:]
        elif "labels" in f: m = f["labels"][:]
        else: m = f[list(f.keys())[0]][:]
    if m.ndim == 3: m = m[:, :, 0]
    return (m > 0).astype(np.uint8)


def find_mask(d, stem):
    num = stem.replace("image_", "")
    for c in (d / f"{stem}.h5", d / f"mask_{num}.h5", d / f"label_{num}.h5"):
        if c.exists(): return c
    return None


S, M = [], []
for split in ("train", "validation", "test"):
    idir, mdir = ROOT / "images" / split, ROOT / "annotations" / split
    pairs = [(i, find_mask(mdir, i.stem)) for i in sorted(idir.glob("*.h5"))]
    pairs = [(i, m) for i, m in pairs if m is not None]
    for ip, mp in tqdm(pairs, desc=split):
        try:
            with h5py.File(ip, "r") as f: sl = f["img"][:, :, 12].astype(np.float32)
            mk = mask_of(mp)            # peut echouer (annotation vide) : ne rien ajouter dans ce cas
            S.append(sl); M.append(mk)
        except Exception:
            continue
S = np.array(S); M = np.array(M)
ref = np.load(OUT / "l4s_masks_v3.npy", mmap_mode="r")
assert S.shape == ref.shape and np.array_equal(M, np.asarray(ref)), "ordre different de l4s_masks_v3.npy : arret"
print("CONTROLE OK (meme ordre que v3). Pente brute (deg) percentiles 0/50/95/99/100 :", np.percentile(S, [0, 50, 95, 99, 100]).round(1))
if np.percentile(S, 99) < 3:
    print("ATTENTION : la pente ne semble pas etre en degres ; envoie-moi cette sortie."); sys.exit(1)

n = len(S); idx = np.random.RandomState(42).permutation(n); ntr, nva = int(.7 * n), int(.15 * n)
sets = {"test (727 patchs)": idx[ntr + nva:], "tous (4839 patchs)": np.arange(n)}
res = {}
for name, ii in sets.items():
    s, m = S[ii].ravel(), M[ii].ravel().astype(bool)
    ls, bg = s[m], s[~m]
    r = {"n_landslide_px": int(m.sum()), "n_other_px": int((~m).sum()),
         "slope_pct_landslide": dict(zip(["p5", "p25", "p50", "p75", "p95"], np.percentile(ls, [5, 25, 50, 75, 95]).round(1).tolist())),
         "slope_pct_other": dict(zip(["p5", "p25", "p50", "p75", "p95"], np.percentile(bg, [5, 25, 50, 75, 95]).round(1).tolist())),
         "landslide_px_share": {"<5deg (regle 2: flood)": float((ls < 5).mean()), "5-15deg (ambigu)": float(((ls >= 5) & (ls <= 15)).mean()), ">15deg (regle 1: landslide)": float((ls > 15).mean())},
         "other_px_share": {"<5deg": float((bg < 5).mean()), "5-15deg": float(((bg >= 5) & (bg <= 15)).mean()), ">15deg": float((bg > 15).mean())},
         "threshold_sweep": {}}
    for t in (5, 10, 15, 20, 25, 30, 34):
        r["threshold_sweep"][f"slope>{t}"] = {"recall_landslide": round(float((ls > t).mean()), 4), "false_rate_other": round(float((bg > t).mean()), 4)}
    res[name] = r
    print("\n=====", name)
    print(json.dumps(r, indent=1))
json.dump(res, open("outputs/arbiter_rules_l4s.json", "w"), indent=1)
print("\necrit : outputs/arbiter_rules_l4s.json")