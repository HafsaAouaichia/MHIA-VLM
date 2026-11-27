"""
Deux PINN valides contre des solutions analytiques.

FloodKW : onde cinematique (approximation des equations de Saint-Venant)
    dh/dt + dq/dx = r ,  q = sqrt(S0)/n * h^(5/3)
    h(x,0)=0 (condition imposee strictement), h(0,t)=0 (penalisation)
    entrees : x, t, pente S0, rugosite de Manning n, intensite de pluie r  -> une seule solution pour toutes les scenes
ConsolidationPINN : consolidation de Terzaghi 1D adimensionnee
    du/dT = d2u/dz2 , u(z,0)=0 , u(0,T)=1 , du/dz(1,T)=0  (u normalise par gamma_w * hs)
"""
import math
import numpy as np
import torch
import torch.nn as nn

KW_LM, KW_TM, KW_HS = 2000.0, 3600.0, 0.1
KW_LS0, KW_LS1 = -3.0, -0.5
KW_N0, KW_N1 = 0.02, 0.12
KW_R0, KW_R1 = 10.0, 150.0


class FloodKW(nn.Module):
    def __init__(self, hidden=96, layers=5):
        super().__init__()
        L, d = [], 5
        for _ in range(layers):
            L += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        L += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*L)

    def forward(self, xh, th, sh, nh, rh):
        return th * nn.functional.softplus(self.net(torch.cat([xh, th, sh, nh, rh], 1)))


class ConsolidationPINN(nn.Module):
    def __init__(self, hidden=64, layers=4):
        super().__init__()
        L, d = [], 2
        for _ in range(layers):
            L += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        L += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*L)

    def forward(self, zeta, T):
        return self.net(torch.cat([zeta, T], 1))


def kw_depth(model, x_m, t_s, S0, n, rain_mmh, device="cpu", chunk=200000):
    """Hauteur d'eau (m) du PINN onde cinematique, vectorisee. x_m, S0 : tableaux ; t_s, n, rain_mmh : scalaires."""
    x = np.clip(np.asarray(x_m, np.float32), 1.0, KW_LM) / KW_LM
    S0 = np.clip(np.asarray(S0, np.float32), 10 ** KW_LS0, 10 ** KW_LS1)
    sh = (np.log10(S0) - KW_LS0) / (KW_LS1 - KW_LS0)
    th = np.full_like(x, min(float(t_s), KW_TM) / KW_TM)
    nh = np.full_like(x, (float(n) - KW_N0) / (KW_N1 - KW_N0))
    rh = np.full_like(x, (float(rain_mmh) - KW_R0) / (KW_R1 - KW_R0))
    out = np.empty(x.size, np.float32)
    f = lambda v, a, b: torch.tensor(v.reshape(-1)[a:b].reshape(-1, 1), device=device)
    with torch.no_grad():
        for a in range(0, x.size, chunk):
            b = min(a + chunk, x.size)
            out[a:b] = (KW_HS * model(f(x, a, b), f(th, a, b), f(sh, a, b), f(nh, a, b), f(rh, a, b))).cpu().numpy().ravel()
    return out.reshape(x.shape)


def kw_analytic(x, t, S0, n, rain_mmh):
    r = rain_mmh / 3.6e6
    heq = (r * x * n / np.sqrt(S0)) ** 0.6
    xc = (np.sqrt(S0) / n) * r ** (2.0 / 3.0) * t ** (5.0 / 3.0)
    return np.where(x < xc, heq, r * t)


def consolidation_u_base(model, T_event, device="cpu"):
    with torch.no_grad():
        return float(model(torch.ones(1, 1, device=device), torch.full((1, 1), float(T_event), device=device)).item())


def infinite_slope_fs(slope_deg, u_pa, c=8000.0, phi_deg=25.0, rho=2000.0, H=8.0):
    al = np.deg2rad(np.clip(slope_deg, 0.5, 80.0))
    sn = rho * 9.81 * H * np.cos(al) ** 2
    tau = rho * 9.81 * H * np.sin(al) * np.cos(al)
    return (c + (sn - u_pa) * math.tan(math.radians(phi_deg))) / tau
