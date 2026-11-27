"""Cree des images RGB de scenes variees a partir de patches Landslide4Sense (bandes 4,3,2 = indices 3,2,1)."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, glob, numpy as np, h5py
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument("--l4s_dir", default=r"..\data\landslide4sense"); p.add_argument("--n", type=int, default=150); p.add_argument("--out", default="lora_data/imgs")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
fs = sorted(glob.glob(os.path.join(a.l4s_dir, "images", "train", "image_*.h5")))
rng = np.random.default_rng(0); fs = [fs[i] for i in rng.choice(len(fs), min(a.n, len(fs)), replace=False)]
for i, f in enumerate(fs):
    with h5py.File(f, "r") as h: x = h[list(h.keys())[0]][...][..., [3, 2, 1]].astype(np.float32)
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    im = Image.fromarray((np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)).resize((256, 256))
    im.save(os.path.join(a.out, f"scene_{i:03d}.png"))
print(len(fs), "images dans", a.out)
