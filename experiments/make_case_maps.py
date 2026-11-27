import os, json, glob
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import ndimage
from scipy.ndimage import zoom

THR, MIN = 0.35, 200
CASES = {
    "Souk Ahras": ("outputs/cases_v3/Souk*_prob.npy", "data/soukahras/soukahras_s2_post.tif"),
    "Sidi Yahia": ("outputs/cases_v3/Sidi*_prob.npy", "data/TEST_DATA/sidi_yahia_2017_s2_post.tif"),
    "Bologhine": ("outputs/cases_v3/Bologhine_land*_prob.npy", "data/TEST_DATA/bolivhine_2021_s2_post.tif"),
}
os.makedirs("outputs/cases_v3", exist_ok=True)
for name, (pp, tif) in CASES.items():
    found = sorted(glob.glob(pp))
    if not found or not os.path.exists(tif):
        print("absent:", name, pp, tif, "| fichiers dans outputs/cases_v3:", os.listdir("outputs/cases_v3")); continue
    prob = np.load(found[0]).astype(np.float32); H, W = prob.shape
    with rasterio.open(tif) as s:
        rgb = s.read([3, 2, 1]).astype(np.float32); res = abs(s.transform.a)
    if rgb.shape[1:] != (H, W):
        rgb = zoom(rgb, (1, H / rgb.shape[1], W / rgb.shape[2]), order=1)
    rgb = np.nan_to_num(rgb)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    img = np.clip((rgb - lo) / (hi - lo + 1e-9), 0, 1).transpose(1, 2, 0)
    m = prob > THR
    lab, _ = ndimage.label(m); sz = np.bincount(lab.ravel()); small = sz < MIN; small[0] = False
    m &= ~small[lab]
    fig, ax = plt.subplots(figsize=(8, 8 * H / W))
    ax.imshow(img)
    ov = np.zeros((H, W, 4)); ov[m] = (1, 0, 0, 0.6)
    ax.imshow(ov)
    ax.set_xticks([]); ax.set_yticks([])
    px_per_km = 1000.0 / 10.0
    L = 5 if W > 1500 else 2
    x0, y0 = W * 0.05, H * 0.95
    ax.plot([x0, x0 + L * px_per_km], [y0, y0], color="white", lw=4)
    ax.text(x0 + L * px_per_km / 2, y0 - H * 0.015, f"{L} km", color="white", ha="center", fontsize=10)
    ax.annotate("N", xy=(W * 0.94, H * 0.12), xytext=(W * 0.94, H * 0.2), color="white", ha="center", fontsize=12, arrowprops=dict(arrowstyle="-|>", color="white", lw=2))
    ax.legend(handles=[Patch(color="red", alpha=0.6, label=f"Landslide probability > {THR}, components $\\geq$ {MIN} px")], loc="upper left", fontsize=8)
    fig.tight_layout()
    out = f"outputs/cases_v3/map_{name.replace(' ', '_')}.png"
    fig.savefig(out, dpi=300); plt.close(fig)
    print("saved", out, "detected px:", int(m.sum()))