"""
rebuild_l4s_14ch.py : patches Landslide4Sense NATIFS (14 canaux : 12 bandes S2 + pente + MNT),
dans le MEME ordre que l4s_patches_v3.npy. Controle : les masques doivent etre identiques a l4s_masks_v3.npy.
Sortie : data/l4s_patches/l4s_patches_14ch.npy  (float16, normalise par patch comme le 22 canaux)
Lancer depuis la racine :  python rebuild_l4s_14ch.py
"""
import sys
from pathlib import Path
import h5py
import numpy as np
from tqdm import tqdm

L4S_ROOT = Path("data/landslide4sense")
OUT_DIR = Path("data/l4s_patches")


def load_img(fp):
    with h5py.File(fp, "r") as f:
        img = f["img"][:]
    return img.transpose(2, 0, 1).astype(np.float32)          # (14,128,128)


def load_mask(fp):
    with h5py.File(fp, "r") as f:
        if "mask" in f: m = f["mask"][:]
        elif "label" in f: m = f["label"][:]
        elif "labels" in f: m = f["labels"][:]
        else: m = f[list(f.keys())[0]][:]
    if m.ndim == 3: m = m[:, :, 0]
    return (m > 0).astype(np.uint8)


def normalize_patch(p):
    out = p.copy()
    for c in range(out.shape[0]):
        mu, sig = out[c].mean(), out[c].std()
        if sig > 1e-6:
            out[c] = np.clip((out[c] - mu) / sig, -5, 5)
    return np.nan_to_num(out, nan=0.0, posinf=3.0, neginf=-3.0)


def find_mask(mask_dir, stem):
    num = stem.replace("image_", "")
    for cand in (mask_dir / f"{stem}.h5", mask_dir / f"mask_{num}.h5", mask_dir / f"label_{num}.h5"):
        if cand.exists():
            return cand
    return None


def main():
    X, Y = [], []
    for split in ("train", "validation", "test"):
        img_dir = L4S_ROOT / "images" / split
        mask_dir = L4S_ROOT / "annotations" / split
        if not img_dir.exists():
            print("dossier absent :", img_dir); continue
        pairs = []
        for ip in sorted(img_dir.glob("*.h5")):
            mp = find_mask(mask_dir, ip.stem)
            if mp is not None:
                pairs.append((ip, mp))
        print(split, len(pairs), "paires")
        for ip, mp in tqdm(pairs, desc=split):
            try:
                img = load_img(ip); m = load_mask(mp)
                X.append(normalize_patch(img).astype(np.float16)); Y.append(m)
            except Exception as e:
                print("erreur", ip.name, e)
    X = np.array(X, dtype=np.float16); Y = np.array(Y, dtype=np.uint8)
    print("patches :", X.shape, " masques :", Y.shape)

    ref = np.load(OUT_DIR / "l4s_masks_v3.npy", mmap_mode="r")
    if ref.shape == Y.shape and np.array_equal(np.asarray(ref), Y):
        print("CONTROLE OK : masques identiques a l4s_masks_v3.npy (meme ordre, meme split)")
    else:
        print("CONTROLE ECHEC : masques differents de l4s_masks_v3.npy (forme", ref.shape, "vs", Y.shape, ")")
        print("-> ne PAS utiliser ce fichier ; envoie-moi cette sortie.")
        sys.exit(1)
    np.save(OUT_DIR / "l4s_patches_14ch.npy", X)
    print("ecrit :", OUT_DIR / "l4s_patches_14ch.npy")


if __name__ == "__main__":
    main()
