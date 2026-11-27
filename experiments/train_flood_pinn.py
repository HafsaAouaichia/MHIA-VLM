import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse, json, math
import numpy as np, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--iters", type=int, default=20000)
p.add_argument("--skip_train", action="store_true")
p.add_argument("--out", default="checkpoints/pinn_flood_kw_v3.pt")
a = p.parse_args()
torch.manual_seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

LM, TM, HS = 2000.0, 3600.0, 0.1
LS0, LS1 = -3.0, -0.5
N0, N1 = 0.02, 0.12
R0, R1 = 10.0, 150.0

class FloodKW(nn.Module):
    def __init__(self, hidden=96, layers=5):
        super().__init__()
        L, d = [], 5
        for _ in range(layers):
            L += [nn.Linear(d, hidden), nn.Tanh()]; d = hidden
        L += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*L)
    def forward(self, xh, th, sh, nh, rh):
        return th * nn.functional.softplus(self.net(torch.cat([xh, th, sh, nh, rh], 1)))

def phys(sh, nh, rh):
    S0 = 10 ** (LS0 + sh * (LS1 - LS0)); n = N0 + nh * (N1 - N0); r = (R0 + rh * (R1 - R0)) / 1000.0 / 3600.0
    return S0, n, r

def analytic(x, t, S0, n, r):
    heq = (r * x * n / np.sqrt(S0)) ** 0.6
    xc = (np.sqrt(S0) / n) * r ** (2.0 / 3.0) * t ** (5.0 / 3.0)
    return np.where(x < xc, heq, r * t)

def run_model(m, x, t, S0, n, r):
    sh = (np.log10(S0) - LS0) / (LS1 - LS0); nh = (n - N0) / (N1 - N0); rh = (r * 3.6e6 - R0) / (R1 - R0)
    f = lambda v: torch.tensor(np.broadcast_to(np.asarray(v, np.float32), np.shape(x)).reshape(-1, 1).copy(), device=dev)
    with torch.no_grad():
        return (HS * m(f(np.asarray(x) / LM), f(np.asarray(t) / TM), f(sh), f(nh), f(rh))).cpu().numpy().reshape(np.shape(x))

if __name__ == "__main__":
    m = FloodKW().to(dev)
    if a.skip_train:
        m.load_state_dict(torch.load(a.out, map_location=dev))
    else:
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, 5000, 0.4)
        N = 4096
        for it in range(a.iters + 1):
            U = lambda: torch.rand(N, 1, device=dev)
            xh = U().requires_grad_(True); th = U().requires_grad_(True); sh, nh, rh = U(), U(), U()
            h = HS * m(xh, th, sh, nh, rh)
            ht = torch.autograd.grad(h.sum(), th, create_graph=True)[0] / TM
            hx = torch.autograd.grad(h.sum(), xh, create_graph=True)[0] / LM
            S0, n, r = phys(sh, nh, rh)
            qx = (torch.sqrt(S0) / n) * (5.0 / 3.0) * (h + 1e-6) ** (2.0 / 3.0) * hx
            l_pde = (((ht + qx - r) / r) ** 2).mean()
            x0 = torch.zeros(N // 4, 1, device=dev); t0 = torch.rand(N // 4, 1, device=dev)
            s0, n0, r0 = (torch.rand(N // 4, 1, device=dev) for _ in range(3))
            l_bc = ((HS * m(x0, t0, s0, n0, r0) / HS) ** 2).mean() * 100.0
            loss = l_pde + l_bc
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if it % 1000 == 0:
                print(f"it {it:6d} loss {loss.item():.3e} pde {l_pde.item():.3e} bc {l_bc.item():.3e}")
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        torch.save(m.state_dict(), a.out)
    m.eval()

    rng = np.random.default_rng(1)
    rel, mae, mxe = [], [], []
    for _ in range(200):
        S0 = 10 ** rng.uniform(LS0, LS1); n = rng.uniform(N0, N1); r = rng.uniform(R0, R1) / 3.6e6
        X, T = np.meshgrid(np.linspace(0.01, 1, 50) * LM, np.linspace(0.02, 1, 50) * TM)
        ha = analytic(X, T, S0, n, r); hp = run_model(m, X, T, S0, n, r)
        rel.append(np.linalg.norm(hp - ha) / np.linalg.norm(ha)); mae.append(np.abs(hp - ha).mean() * 1000); mxe.append(np.abs(hp - ha).max() * 1000)
    res = {"pinn_vs_analytic_kinematic_wave": dict(rel_L2_median=float(np.median(rel)), rel_L2_p90=float(np.percentile(rel, 90)),
                                                   MAE_mm_mean=float(np.mean(mae)), max_err_mm_p90=float(np.percentile(mxe, 90)))}
    sc = {}
    for rain in (25, 50, 100, 150):
        r = rain / 3.6e6
        sc[str(rain)] = dict(h_equilibre_mm={f"S0={s}": float(1000 * analytic(np.array(500.0), np.array(3600.0), s, 0.05, r)) for s in (0.005, 0.02, 0.1)},
                            h_pinn_mm={f"S0={s}": float(1000 * run_model(m, np.array([500.0]), np.array([3600.0]), s, 0.05, r)[0]) for s in (0.005, 0.02, 0.1)})
    res["scenarios_x500m_t1h_n0.05"] = sc
    os.makedirs("outputs/results", exist_ok=True)
    json.dump(res, open("outputs/results/pinn_flood_v3.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
