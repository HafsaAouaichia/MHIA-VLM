"""ECE (15 classes de confiance egales) + diagramme de fiabilite, modeles deployes, entree complete, jeux de test.
Probabilite = P(classe positive) par pixel (meme definition que eval_landslide_pooled.py). Pixels flood a -1 exclus.
Sorties : outputs/results/ece_reliability.json, outputs/figures/reliability.png / .pdf
Lancer depuis la racine :  python ece_reliability.py"""
import sys, json, os
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
from src.models.segformer_22ch import build_segformer_22ch

NB = 15; edges = np.linspace(0, 1, NB + 1)
FLOOD_CK = "outputs/best_segformer_flood_dropout_fixedmask_s0.pt"
LS_CK = "outputs/best_segformer_landslide_v3_adainit.pt"

def load(path):
    m = build_segformer_22ch().cuda(); ck = torch.load(path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck); return m.eval()

class Acc:
    def __init__(s): s.n = np.zeros(NB); s.conf = np.zeros(NB); s.pos = np.zeros(NB)
    def add(s, p, y):
        b = np.clip(np.digitize(p, edges) - 1, 0, NB - 1)
        np.add.at(s.n, b, 1); np.add.at(s.conf, b, p); np.add.at(s.pos, b, y)
    def result(s):
        m = s.n > 0; acc = np.where(m, s.pos / np.maximum(s.n, 1), np.nan); cf = np.where(m, s.conf / np.maximum(s.n, 1), np.nan)
        ece = float(np.nansum(s.n / s.n.sum() * np.abs(acc - cf)))
        # ECE restreint aux pixels incertains (0.05 < p < 0.95) : moins dominee par la classe majoritaire
        mid = (np.arange(NB) >= 1) & (np.arange(NB) <= NB - 2) & m
        ece_mid = float(np.nansum(s.n[mid] * np.abs(acc[mid] - cf[mid])) / max(s.n[mid].sum(), 1))
        return dict(ece=round(ece, 4), ece_uncertain_pixels=round(ece_mid, 4), n_pixels=int(s.n.sum()),
                    frac_uncertain=round(float(s.n[mid].sum() / s.n.sum()), 4),
                    bins=[dict(lo=round(edges[i], 3), n=int(s.n[i]), conf=None if not m[i] else round(float(cf[i]), 4),
                               acc=None if not m[i] else round(float(acc[i]), 4)) for i in range(NB)])

out = {}
# --- flood : Sen1Floods11 test ---
from src.data.dataset_flood_full import Sen1Floods11FullDataset, read_tif
ds = Sen1Floods11FullDataset("test"); mf = load(FLOOD_CK); a = Acc()
with torch.no_grad():
    for i in range(len(ds)):
        x, _ = ds[i]; raw = read_tif(ds.samples[i][2], band1=True)
        lg = F.interpolate(mf(pixel_values=x[None].cuda()).logits, size=(512, 512), mode="bilinear", align_corners=False)
        p = lg.softmax(1)[0, 1].cpu().numpy(); v = raw != -1
        a.add(p[v], (raw[v] == 1).astype(float))
out["flood"] = a.result(); del mf; torch.cuda.empty_cache()
# --- landslide : L4S, test du split fixe (727) ---
X = np.load("data/l4s_patches/l4s_patches_v3.npy", mmap_mode="r"); Y = np.load("data/l4s_patches/l4s_masks_v3.npy", mmap_mode="r")
n = len(X); idx = np.random.RandomState(42).permutation(n); te = np.sort(idx[int(0.70 * n) + int(0.15 * n):])
ml = load(LS_CK); a = Acc()
with torch.no_grad():
    for i in range(0, len(te), 16):
        ii = te[i:i + 16]; x = torch.from_numpy(X[ii].copy()).float().cuda(); y = (Y[ii] == 1).astype(float)
        p = F.interpolate(ml(pixel_values=x).logits, size=(128, 128), mode="bilinear", align_corners=False).softmax(1)[:, 1].cpu().numpy()
        a.add(p.ravel(), y.ravel())
out["landslide"] = a.result()
for k in out: print(k, {q: out[k][q] for q in ("ece", "ece_uncertain_pixels", "frac_uncertain", "n_pixels")})
os.makedirs("outputs/results", exist_ok=True); os.makedirs("outputs/figures", exist_ok=True)
json.dump(out, open("outputs/results/ece_reliability.json", "w"), indent=2)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, figsize=(8, 6.4), gridspec_kw=dict(height_ratios=[3, 1]), sharex="col")
for j, (k, ttl) in enumerate((("flood", "Flood (Sen1Floods11 test)"), ("landslide", "Landslide (Landslide4Sense test)"))):
    b = [q for q in out[k]["bins"] if q["n"] > 0]; c = [q["conf"] for q in b]; ac = [q["acc"] for q in b]
    ax[0, j].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax[0, j].plot(c, ac, "o-", ms=4, label=f"Model (ECE = {out[k]['ece']:.4f})")
    ax[0, j].set_ylabel("Observed positive frequency"); ax[0, j].set_title(ttl, fontsize=10); ax[0, j].legend(fontsize=8)
    ax[1, j].bar([q["lo"] + 0.5 / NB for q in out[k]["bins"]], [max(q["n"], 0.5) for q in out[k]["bins"]], width=1 / NB * 0.9)
    ax[1, j].set_yscale("log"); ax[1, j].set_xlabel("Predicted probability"); ax[1, j].set_ylabel("Pixels")
plt.tight_layout(); plt.savefig("outputs/figures/reliability.png", dpi=300); plt.savefig("outputs/figures/reliability.pdf")
print("figure : outputs/figures/reliability.png")
