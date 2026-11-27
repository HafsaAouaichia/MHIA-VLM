"""
eval_landslide_pinn_v2.py
Charge de pluie variable selon l'humidite topographique (derivee du MNT), pression interstitielle fournie par le PINN
de consolidation, puis FS en pente infinie. Compare l'AUC a la pente seule sur Landslide4Sense.

  python eval_landslide_pinn_v2.py --l4s_dir data\landslide4sense --split test
Les bandes de l'ensemble sont normalisees (moyenne ~1) : la pente en degres = bande12 * pente_moyenne_ref.
La constante n'etant pas connue, on teste plusieurs valeurs (--refs).
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, glob, json, math
import numpy as np, torch, torch.nn as nn, h5py
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("--l4s_dir", default=r"data\landslide4sense")
p.add_argument("--split", default="test")
p.add_argument("--ckpt", default="checkpoints/pinn_consolidation_v3.pt")
p.add_argument("--refs", type=float, nargs="+", default=[10, 15, 20, 25])
p.add_argument("--event_hours", type=float, default=72.0)
p.add_argument("--cv", type=float, default=5e-5)
p.add_argument("--H", type=float, default=8.0)
p.add_argument("--hs_max", type=float, default=3.0)
p.add_argument("--twi_lo", type=float, default=6.0)
p.add_argument("--twi_hi", type=float, default=12.0)
p.add_argument("--c", type=float, default=8000.0)
p.add_argument("--phi", type=float, default=25.0)
p.add_argument("--rho", type=float, default=2000.0)
p.add_argument("--max_patches", type=int, default=1000)
a = p.parse_args()

class ConsolidationPINN(nn.Module):
    def __init__(self, hidden=64, layers=4):
        super().__init__()
        L, d = [], 2
        for _ in range(layers):
            L += [nn.Linear(d, hidden), nn.Tanh()]; d = hidden
        L += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*L)
    def forward(self, zeta, T):
        return self.net(torch.cat([zeta, T], 1))

m = ConsolidationPINN(); m.load_state_dict(torch.load(a.ckpt, map_location="cpu")); m.eval()
Tev = a.cv * a.event_hours * 3600 / a.H ** 2
with torch.no_grad():
    ub = float(m(torch.ones(1, 1), torch.full((1, 1), Tev)).item())

def flow_acc(dem):
    n, mm = dem.shape
    acc = np.ones((n, mm))
    order = np.argsort(-dem, axis=None)
    nb = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    dist = [math.sqrt(2), 1, math.sqrt(2), 1, 1, math.sqrt(2), 1, math.sqrt(2)]
    for idx in order:
        i, j = divmod(int(idx), mm)
        best, bi, bj = 0.0, -1, -1
        for (di, dj), d in zip(nb, dist):
            ii, jj = i + di, j + dj
            if 0 <= ii < n and 0 <= jj < mm:
                g = (dem[i, j] - dem[ii, jj]) / d
                if g > best: best, bi, bj = g, ii, jj
        if bi >= 0: acc[bi, bj] += acc[i, j]
    return acc

masks = sorted(glob.glob(os.path.join(a.l4s_dir, "annotations", a.split, "mask_*.h5")))[: a.max_patches]
REL, ACC, Y = [], [], []
for mf in masks:
    imf = os.path.join(a.l4s_dir, "images", a.split, os.path.basename(mf).replace("mask_", "image_"))
    with h5py.File(imf, "r") as h: img = h[list(h.keys())[0]][...]
    with h5py.File(mf, "r") as h: y = h[list(h.keys())[0]][...]
    REL.append(img[..., 12].astype(np.float32)); ACC.append(flow_acc(img[..., 13].astype(np.float64)).astype(np.float32)); Y.append(y)
REL, ACC, Y = np.stack(REL), np.stack(ACC), np.stack(Y).astype(int)
rng = np.random.default_rng(0)
idx = rng.choice(Y.size, min(Y.size, 2_000_000), replace=False)
gw, g, phi = 9810.0, 9.81, math.radians(a.phi)
out = {"n_patches": len(masks), "u_star_base": ub, "T_event": Tev, "landslide_rate": float(Y.mean()), "by_ref": {}}
out["AUC_acc_only"] = float(roc_auc_score(Y.ravel()[idx], ACC.ravel()[idx]))
out["AUC_rel_slope_only"] = float(roc_auc_score(Y.ravel()[idx], REL.ravel()[idx]))
for ref in a.refs:
    sl = np.clip(REL * ref, 0.5, 80.0); al = np.deg2rad(sl)
    twi = np.log((ACC * 100.0) / (10.0 * np.tan(al)))
    w = np.clip((twi - a.twi_lo) / (a.twi_hi - a.twi_lo), 0, 1)
    sn = a.rho * g * a.H * np.cos(al) ** 2; tau = a.rho * g * a.H * np.sin(al) * np.cos(al)
    fs_dry = (a.c + sn * math.tan(phi)) / tau
    fs_u = (a.c + (sn - gw * a.hs_max * w * ub) * math.tan(phi)) / tau
    f = lambda x: float(roc_auc_score(Y.ravel()[idx], x.ravel()[idx]))
    out["by_ref"][str(ref)] = dict(AUC_slope=f(sl), AUC_FS_dry=f(-fs_dry), AUC_FS_PINN=f(-fs_u), AUC_TWI=f(twi),
                                  FS_lt1_dry_pct=float((fs_dry < 1).mean() * 100), FS_lt1_PINN_pct=float((fs_u < 1).mean() * 100))
os.makedirs("outputs/results", exist_ok=True)
json.dump(out, open("outputs/results/pinn_landslide_v3_eval.json", "w"), indent=2)
print(json.dumps(out, indent=2))
