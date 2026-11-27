"""
Thermo_Poro_Mécanique_pinn_alg_v2.py
PINN Landslide - Version améliorée avec pondération des pentes fortes
Entraînement sur DEM réel d'Algiers
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import gc
import rasterio
from scipy.ndimage import zoom

G = 9.81
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LandslidePINN(nn.Module):
    """PINN Landslide - Version améliorée"""
    def __init__(self, hidden=128, layers=6):
        super().__init__()
        nets = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            nets += [nn.Linear(hidden, hidden), nn.Tanh()]
        nets += [nn.Linear(hidden, 4)]
        self.net = nn.Sequential(*nets)
        
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        inp = torch.cat([x, y, t], dim=1)
        out = self.net(inp)
        p = torch.exp(out[:, 0:1]) * 1000          # Pression > 0 (Pa)
        u = torch.tanh(out[:, 1:2]) * 0.5          # Déplacement horizontal max 0.5m
        w = torch.tanh(out[:, 2:3]) * 0.5          # Déplacement vertical max 0.5m
        FS = torch.sigmoid(out[:, 3:4]) * 2.5 + 0.5  # FS ∈ [0.5, 3.0]
        return p, u, w, FS


# ─── CHARGEMENT DU DEM RÉEL ────────────────────────────────────────────

def load_dem(dem_path="data/MHIA_Algiers/algiers_dem.tif", downsample=5):
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
        bounds = src.bounds
    
    dem = np.nan_to_num(dem, nan=0.0)
    if downsample > 1:
        dem = zoom(dem, 1/downsample, order=1)
    
    # Calcul de la pente
    dz_dx = np.gradient(dem, 10, axis=1)
    dz_dy = np.gradient(dem, 10, axis=0)
    slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    
    ny, nx = dem.shape
    x_coords = np.linspace(bounds.left, bounds.right, nx)
    y_coords = np.linspace(bounds.top, bounds.bottom, ny)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords, indexing='xy')
    
    print(f"✅ DEM Algiers chargé: {dem.shape}")
    print(f"   Pente moyenne: {slope.mean():.1f}°, max: {slope.max():.1f}°")
    print(f"   Zones pente > 30°: {(slope > 30).sum():,} px ({(slope > 30).mean()*100:.1f}%)")
    
    return dem, slope, x_grid, y_grid, bounds


def interpolate_from_grid(x_np, y_np, x_grid, y_grid, data):
    nx, ny = x_grid.shape
    xi = np.searchsorted(x_grid[0, :], x_np) - 1
    yi = np.searchsorted(y_grid[:, 0], y_np) - 1
    xi = np.clip(xi, 0, nx - 2)
    yi = np.clip(yi, 0, ny - 2)
    wx = np.clip((x_np - x_grid[0, xi]) / (x_grid[0, xi+1] - x_grid[0, xi] + 1e-6), 0, 1)
    wy = np.clip((y_np - y_grid[yi, 0]) / (y_grid[yi+1, 0] - y_grid[yi, 0] + 1e-6), 0, 1)
    v00 = data[yi, xi]; v01 = data[yi, xi+1]; v10 = data[yi+1, xi]; v11 = data[yi+1, xi+1]
    return (1-wx)*(1-wy)*v00 + wx*(1-wy)*v01 + (1-wx)*wy*v10 + wx*wy*v11


class RealTopography:
    """Topographie réelle d'Algiers"""
    def __init__(self, dem_path="data/MHIA_Algiers/algiers_dem.tif", downsample=5):
        self.dem, self.slope, self.x_grid, self.y_grid, self.bounds = load_dem(dem_path, downsample)
        self.x_min = self.bounds.left
        self.x_max = self.bounds.right
        self.y_min = self.bounds.bottom
        self.y_max = self.bounds.top
        self.risk_zones = self.slope > 30
    
    def get_slope(self, x, y):
        x_np = x.detach().cpu().numpy().flatten()
        y_np = y.detach().cpu().numpy().flatten()
        slope_np = interpolate_from_grid(x_np, y_np, self.x_grid, self.y_grid, self.slope)
        return torch.tensor(slope_np, dtype=x.dtype, device=x.device).reshape(-1, 1)
    
    def get_slope_weight(self, x, y):
        """Poids pour les zones de forte pente (pour l'entraînement)"""
        slope = self.get_slope(x, y)
        weight = torch.ones_like(slope)
        weight[slope > 30] = 2.0
        weight[slope > 45] = 5.0
        return weight


# ─── RÉSIDUS AVEC PONDÉRATION ──────────────────────────────────────────

def compute_residuals(model, x, y, t, topo):
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    p, u, w, FS = model(x, y, t)

    def grad(f, var):
        result = torch.autograd.grad(
            f, var,
            grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True,
            allow_unused=True
        )[0]
        if result is None:
            return torch.zeros_like(var)
        return result

    # Paramètres géotechniques (Tell Atlas - sols argileux)
    Cv = 5e-5        # Coefficient consolidation (m²/s)
    c = 8000         # Cohésion (Pa) - augmenté pour sols rocheux
    phi = torch.deg2rad(torch.tensor(25.0, device=x.device))
    rho = 2000       # Densité (kg/m³)
    H = 8.0          # Épaisseur couche instable (m)

    # Pente réelle
    alpha = topo.get_slope(x, y)
    alpha = torch.deg2rad(torch.clamp(alpha, 1, 60))

    # 1. Consolidation (diffusion pression)
    p_t = grad(p, t)
    p_x = grad(p, x)
    p_xx = grad(p_x, x)
    p_y = grad(p, y)
    p_yy = grad(p_y, y)
    
    p_t = torch.clamp(p_t, -1e4, 1e4)
    p_xx = torch.clamp(p_xx, -1e6, 1e6)
    p_yy = torch.clamp(p_yy, -1e6, 1e6)
    R_cons = p_t - Cv * (p_xx + p_yy)

    # 2. Équilibre des déplacements
    F_drive = rho * G * H * torch.sin(alpha) - p * torch.sin(alpha) * 0.5
    u_t = grad(u, t)
    u_tt = grad(u_t, t)
    u_tt = torch.clamp(u_tt, -1e2, 1e2)
    R_disp = u_tt - F_drive / (rho * H + 1e-6)

    # 3. Mohr-Coulomb pour FS
    sigma_n = rho * G * H * torch.cos(alpha)
    tau = rho * G * H * torch.sin(alpha) + 1e-6
    FS_mc = (c + (sigma_n - p) * torch.tan(phi)) / tau
    FS_mc = torch.clamp(FS_mc, 0.5, 3.0)
    R_safe = FS - FS_mc

    # ✅ Pondération pour les zones de forte pente
    slope_weight = topo.get_slope_weight(x, y)
    R_safe = R_safe * slope_weight

    # Normalisation
    R_cons = R_cons / 1e5
    R_disp = R_disp / 1e2
    R_safe = R_safe / 1.0

    return R_cons, R_disp, R_safe


# ─── ENTRAÎNEMENT ──────────────────────────────────────────────────────

def train_landslide_algiers(epochs=5000, n_colloc=1000, lr=1e-3, device="cuda"):
    topo = RealTopography(downsample=10)
    
    X_MIN, X_MAX = topo.x_min, topo.x_max
    Y_MIN, Y_MAX = topo.y_min, topo.y_max
    T_MAX = 86400.  # 24h

    model = LandslidePINN(hidden=128, layers=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=500, factor=0.5)

    losses = []
    losses_pde, losses_ic, losses_bc = [], [], []
    
    best_loss = float('inf')
    patience_counter = 0
    best_state = None

    print("\n" + "=" * 60)
    print("PINN Landslide - Version améliorée (pondération pentes fortes)")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Domaine: {int((X_MAX-X_MIN)/1000)}km × {int((Y_MAX-Y_MIN)/1000)}km")
    print(f"Epochs: {epochs} | Colloc: {n_colloc}")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Points de collocation
        x = (torch.rand(n_colloc, 1) * (X_MAX - X_MIN) + X_MIN).to(device)
        y = (torch.rand(n_colloc, 1) * (Y_MAX - Y_MIN) + Y_MIN).to(device)
        t = (torch.rand(n_colloc, 1) * T_MAX).to(device)

        R_cons, R_disp, R_safe = compute_residuals(model, x, y, t, topo)
        loss_pde = (R_cons**2 + R_disp**2 + R_safe**2).mean()

        # Condition initiale (t=0) - sol sec
        n_ic = 250
        x0 = (torch.rand(n_ic, 1) * (X_MAX - X_MIN) + X_MIN).to(device)
        y0 = (torch.rand(n_ic, 1) * (Y_MAX - Y_MIN) + Y_MIN).to(device)
        t0 = torch.zeros(n_ic, 1).to(device)
        p0, u0, w0, FS0 = model(x0, y0, t0)
        p_init = 1500.0
        loss_ic = ((p0 - p_init)**2 / 1e6 + (FS0 - 1.5)**2).mean()

        # Condition limite (pluie en surface)
        n_bc = 250
        x_bc = (torch.rand(n_bc, 1) * (X_MAX - X_MIN) + X_MIN).to(device)
        y_bc = torch.full((n_bc, 1), Y_MAX * 0.8).to(device)
        t_bc = (torch.rand(n_bc, 1) * T_MAX).to(device)
        p_bc, u_bc, w_bc, _ = model(x_bc, y_bc, t_bc)
        # ✅ Pluie plus intense : 40-80mm sur 24h
        p_rain = 8000.0 + 5000.0 * torch.sin(t_bc / T_MAX * np.pi)
        loss_bc = ((p_bc - p_rain)**2 / 1e6).mean()

        # Loss totale (pondérations équilibrées)
        loss = loss_pde + 15.0 * loss_ic + 8.0 * loss_bc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step(loss)

        losses.append(loss.item())
        losses_pde.append(loss_pde.item())
        losses_ic.append(loss_ic.item())
        losses_bc.append(loss_bc.item())

        # Early stopping
        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 800:
                print(f"\n⚠️ Early stopping à l'epoch {epoch}")
                break

        if epoch % 500 == 0:
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        if epoch % 500 == 0 or epoch == 1:
            print(f"Ep {epoch:5d} | Loss={loss.item():.4f} | "
                  f"PDE={loss_pde.item():.4f} | IC={loss_ic.item():.4f} | BC={loss_bc.item():.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✅ Meilleur modèle restauré (loss={best_loss:.4f})")

    return model, losses, losses_pde, losses_ic, losses_bc, topo


# ─── VISUALISATION ─────────────────────────────────────────────────────

def visualize_results(model, losses, topo, device="cuda"):
    model.eval()
    X_MIN, X_MAX = topo.x_min, topo.x_max
    Y_MIN, Y_MAX = topo.y_min, topo.y_max
    N = 80

    x_ = torch.linspace(X_MIN, X_MAX, N, device=device)
    y_ = torch.linspace(Y_MIN, Y_MAX, N, device=device)
    XX, YY = torch.meshgrid(x_, y_, indexing='ij')
    x_g = XX.reshape(-1, 1)
    y_g = YY.reshape(-1, 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("PINN Landslide - Algiers (version améliorée)", fontsize=16, fontweight='bold')

    times = [(0, "t = 0h"), (43200, "t = 12h"), (86400, "t = 24h")]

    for col, (t_val, t_label) in enumerate(times):
        t_g = torch.full_like(x_g, t_val)
        with torch.no_grad():
            p, u, w, FS = model(x_g, y_g, t_g)

        p_np = p.cpu().numpy().reshape(N, N) / 1000
        FS_np = FS.cpu().numpy().reshape(N, N)

        im0 = axes[0, col].imshow(p_np.T, origin='lower',
            extent=[X_MIN/1000, X_MAX/1000, Y_MIN/1000, Y_MAX/1000],
            cmap='YlOrRd', vmin=0, vmax=12)
        axes[0, col].set_title(f"Pression pore (kPa)\n{t_label}")
        axes[0, col].set_xlabel("x (km)"); axes[0, col].set_ylabel("y (km)")
        plt.colorbar(im0, ax=axes[0, col])

        im1 = axes[1, col].imshow(FS_np.T, origin='lower',
            extent=[X_MIN/1000, X_MAX/1000, Y_MIN/1000, Y_MAX/1000],
            cmap='RdYlGn', vmin=0.5, vmax=2.5)
        x_arr = np.linspace(X_MIN/1000, X_MAX/1000, N)
        y_arr = np.linspace(Y_MIN/1000, Y_MAX/1000, N)
        axes[1, col].contour(x_arr, y_arr, FS_np.T, levels=[1.0], colors='red', linewidths=2)
        axes[1, col].set_title(f"FS (rouge=FS<1)\n{t_label}")
        axes[1, col].set_xlabel("x (km)"); axes[1, col].set_ylabel("y (km)")
        plt.colorbar(im1, ax=axes[1, col])

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/pinn_landslide_algiers_v2.png", dpi=150)
    plt.close()
    print("✅ Figure: outputs/pinn_landslide_algiers_v2.png")


def plot_convergence(losses):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].semilogy(losses)
    axes[0].set_xlabel('Itération')
    axes[0].set_ylabel('Loss totale')
    axes[0].set_title('Convergence PINN Landslide (amélioré)')
    axes[0].grid(True)
    axes[1].plot(losses[-200:])
    axes[1].set_xlabel('Itération (dernières 200)')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Convergence finale')
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig("outputs/pinn_landslide_convergence_v2.png", dpi=150)
    plt.close()
    print("✅ Convergence: outputs/pinn_landslide_convergence_v2.png")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model, losses, _, _, _, topo = train_landslide_algiers(
        epochs=5000,
        n_colloc=1000,
        lr=1e-3,
        device=device
    )

    visualize_results(model, losses, topo, device=device)
    plot_convergence(losses)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pinn_landslide_algiers_v2.pt")
    print(f"\n✅ Modèle sauvegardé: checkpoints/pinn_landslide_algiers_v2.pt")
    print(f"Loss finale: {losses[-1]:.4f}")