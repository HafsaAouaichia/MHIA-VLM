"""
train_landslide_pinn.py
PINN de consolidation (Terzaghi 1D) pour l'infiltration de pluie dans une pente, puis facteur de securite en pente infinie.

Probleme (adimensionne) : du/dT = d2u/dzeta2 sur zeta in [0,1], T = Cv t / H^2
  CI : u(zeta,0)=0        CL : u(0,T)=1 (surface, pression imposee par la charge de pluie)   u_zeta(1,T)=0 (base imperméable)
  u est normalise par u_s = gamma_w * hs ; la solution est universelle (independante de la scene).
La dependance a la scene vient du MNT (pente alpha) dans le facteur de securite :
  FS = (c + (rho g H cos^2(a) - u_f) tan(phi)) / (rho g H sin(a) cos(a)),  u_f = u_s * u*(1, T_event)

Usage :
  python train_landslide_pinn.py                     entraine + valide contre la solution analytique
  python train_landslide_pinn.py --l4s_dir data/landslide4sense/TrainData   ajoute l'AUC sur Landslide4Sense
Sorties : checkpoints/pinn_consolidation_v3.pt , outputs/results/pinn_landslide_v3.json
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, glob, json, math
import numpy as np, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--skip_train", action="store_true")
p.add_argument("--iters", type=int, default=12000)
p.add_argument("--tmax", type=float, default=1.0)
p.add_argument("--event_hours", type=float, default=72.0)
p.add_argument("--cv", type=float, default=5e-5)
p.add_argument("--H", type=float, default=8.0)
p.add_argument("--hs", type=float, default=1.0)
p.add_argument("--c", type=float, default=8000.0)
p.add_argument("--phi", type=float, default=25.0)
p.add_argument("--rho", type=float, default=2000.0)
p.add_argument("--l4s_dir", type=str, default="")
p.add_argument("--split", type=str, default="test")
p.add_argument("--slope_idx", type=int, default=12)
p.add_argument("--max_patches", type=int, default=1000)
p.add_argument("--out", type=str, default="checkpoints/pinn_consolidation_v3.pt")
a = p.parse_args()
torch.manual_seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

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

def analytic(zeta, T, nterms=400):
    zeta, T = np.asarray(zeta, float), np.asarray(T, float)
    u = np.ones_like(zeta)
    for k in range(nterms):
        m = (2 * k + 1) * math.pi / 2
        u = u - 4 / ((2 * k + 1) * math.pi) * np.sin(m * zeta) * np.exp(-(m ** 2) * T)
    return u

if __name__ == "__main__":
    model = ConsolidationPINN().to(dev)
    if a.skip_train:
        model.load_state_dict(torch.load(a.out, map_location=dev))
        a.iters = -1
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, 4000, 0.4)
    N = 4096
    for it in range(a.iters + 1):
        z = torch.rand(N, 1, device=dev, requires_grad=True)
        T = (a.tmax * torch.rand(N, 1, device=dev) ** 2).requires_grad_(True)
        u = model(z, T)
        ut = torch.autograd.grad(u.sum(), T, create_graph=True)[0]
        uz = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
        uzz = torch.autograd.grad(uz.sum(), z, create_graph=True)[0]
        l_pde = ((ut - uzz) ** 2).mean()
        z0 = torch.rand(N // 2, 1, device=dev); l_ic = (model(z0, torch.zeros_like(z0)) ** 2).mean()
        T1 = a.tmax * torch.rand(N // 2, 1, device=dev) ** 2
        l_top = ((model(torch.zeros_like(T1), T1) - 1) ** 2).mean()
        zb = torch.ones(N // 2, 1, device=dev, requires_grad=True)
        ub = model(zb, T1); l_bot = (torch.autograd.grad(ub.sum(), zb, create_graph=True)[0] ** 2).mean()
        loss = l_pde + 20 * l_ic + 20 * l_top + 5 * l_bot
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 1000 == 0:
            print(f"it {it:6d} loss {loss.item():.3e} pde {l_pde.item():.2e} ic {l_ic.item():.2e} top {l_top.item():.2e} bot {l_bot.item():.2e}")
    if not a.skip_train:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save(model.state_dict(), a.out)
    model.eval()

    zg, Tg = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0.005, a.tmax, 100))
    with torch.no_grad():
        up = model(torch.tensor(zg.reshape(-1, 1), dtype=torch.float32, device=dev),
                   torch.tensor(Tg.reshape(-1, 1), dtype=torch.float32, device=dev)).cpu().numpy().reshape(zg.shape)
    ua = analytic(zg, Tg)
    res = {"pinn_vs_analytic": dict(rel_L2=float(np.linalg.norm(up - ua) / np.linalg.norm(ua)),
                                    MAE=float(np.abs(up - ua).mean()), max_abs=float(np.abs(up - ua).max()))}
    Tev = a.cv * a.event_hours * 3600 / a.H ** 2
    res["T_event"] = float(Tev)

    def u_base(T):
        with torch.no_grad():
            return float(model(torch.ones(1, 1, device=dev), torch.full((1, 1), float(T), device=dev)).item())
    res["u_base_pinn_vs_analytic_at_Tevent"] = dict(pinn=u_base(Tev), analytic=float(analytic(np.array([1.0]), np.array([Tev]))[0]))

    gw, g = 9810.0, 9.81
    def fs_map(slope_deg, u_star_base):
        al = np.deg2rad(np.clip(slope_deg, 0.5, 80))
        sn = a.rho * g * a.H * np.cos(al) ** 2
        tau = a.rho * g * a.H * np.sin(al) * np.cos(al)
        return (a.c + (sn - gw * a.hs * u_star_base) * math.tan(math.radians(a.phi))) / tau
    ub = u_base(Tev)
    sl = np.array([5, 10, 15, 20, 25, 30, 35, 40])
    res["FS_table"] = {str(s): dict(dry=float(fs_map(s, 0)), event=float(fs_map(s, ub))) for s in sl}

    print(json.dumps(res, indent=2))
    if a.l4s_dir:
        import h5py
        from sklearn.metrics import roc_auc_score
        masks = sorted(glob.glob(os.path.join(a.l4s_dir, "annotations", a.split, "mask_*.h5")))[: a.max_patches]
        files = masks
        S, Y = [], []
        for mf in masks:
            imf = os.path.join(a.l4s_dir, "images", a.split, os.path.basename(mf).replace("mask_", "image_"))
            if not os.path.exists(imf): continue
            with h5py.File(imf, "r") as h: img = h[list(h.keys())[0]][...]
            with h5py.File(mf, "r") as h: m = h[list(h.keys())[0]][...]
            S.append(img[..., a.slope_idx].ravel()); Y.append(m.ravel())
        if not S:
            print("aucun couple image/masque trouve dans", a.l4s_dir, "(", len(files), "fichiers h5 )")
            raise SystemExit
        S, Y = np.concatenate(S), np.concatenate(Y).astype(int)
        idx = np.random.choice(len(S), min(len(S), 2_000_000), replace=False); S, Y = S[idx], Y[idx]
        auc_slope = roc_auc_score(Y, S)
        auc_fs_dry = roc_auc_score(Y, -fs_map(S, 0.0))
        auc_fs_evt = roc_auc_score(Y, -fs_map(S, ub))
        res["landslide4sense"] = dict(n_patches=len(files), n_pixels=int(len(S)), slope_deg_mean=float(S.mean()),
                                      AUC_slope=float(auc_slope), AUC_FS_dry=float(auc_fs_dry), AUC_FS_event=float(auc_fs_evt))
    os.makedirs("outputs/results", exist_ok=True)
    json.dump(res, open("outputs/results/pinn_landslide_v3.json", "w"), indent=2)
    print(json.dumps(res, indent=2))