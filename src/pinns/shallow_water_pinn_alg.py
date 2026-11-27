"""
shallow_water_pinn_alg_v4.py - VERSION AVEC ENTRÉE D'EAU
PINN Shallow Water - Entraînement sur DEM réel d'Algiers avec pluie + inflow
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import gc
import rasterio
from scipy.ndimage import zoom

g = 9.81
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ShallowWaterPINN(nn.Module):
    def __init__(self, hidden=96, layers=5):
        super().__init__()
        nets = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            nets += [nn.Linear(hidden, hidden), nn.Tanh()]
        nets += [nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*nets)
        
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        inp = torch.cat([x, y, t], dim=1)
        out = self.net(inp)
        h = torch.exp(out[:, 0:1]) + 0.01
        u = torch.tanh(out[:, 1:2]) * 5.0
        v = torch.tanh(out[:, 2:3]) * 5.0
        return h, u, v


def load_dem(dem_path="data/MHIA_Algiers/algiers_dem.tif", downsample=5):
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
        bounds = src.bounds
    
    dem = np.nan_to_num(dem, nan=0.0)
    if downsample > 1:
        dem = zoom(dem, 1/downsample, order=1)
    
    ny, nx = dem.shape
    x_coords = np.linspace(bounds.left, bounds.right, nx)
    y_coords = np.linspace(bounds.top, bounds.bottom, ny)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords, indexing='xy')
    
    return dem, x_grid, y_grid, bounds


def get_zb_np(x_np, y_np, x_grid, y_grid, dem):
    nx, ny = x_grid.shape
    xi = np.searchsorted(x_grid[0, :], x_np) - 1
    yi = np.searchsorted(y_grid[:, 0], y_np) - 1
    xi = np.clip(xi, 0, nx - 2)
    yi = np.clip(yi, 0, ny - 2)
    wx = np.clip((x_np - x_grid[0, xi]) / (x_grid[0, xi+1] - x_grid[0, xi] + 1e-6), 0, 1)
    wy = np.clip((y_np - y_grid[yi, 0]) / (y_grid[yi+1, 0] - y_grid[yi, 0] + 1e-6), 0, 1)
    v00 = dem[yi, xi]; v01 = dem[yi, xi+1]; v10 = dem[yi+1, xi]; v11 = dem[yi+1, xi+1]
    return (1-wx)*(1-wy)*v00 + wx*(1-wy)*v01 + (1-wx)*wy*v10 + wx*wy*v11


class Topography:
    def __init__(self, dem_path="data/MHIA_Algiers/algiers_dem.tif", downsample=5):
        self.dem, self.x_grid, self.y_grid, self.bounds = load_dem(dem_path, downsample)
        self.x_min = self.bounds.left
        self.x_max = self.bounds.right
        self.y_min = self.bounds.bottom
        self.y_max = self.bounds.top
        self.zb_x_grad = np.gradient(self.dem, 10, axis=1)
        self.zb_y_grad = np.gradient(self.dem, 10, axis=0)
    
    def get_zb_grad(self, x, y):
        x_np = x.detach().cpu().numpy().flatten()
        y_np = y.detach().cpu().numpy().flatten()
        zbx_np = get_zb_np(x_np, y_np, self.x_grid, self.y_grid, self.zb_x_grad)
        zby_np = get_zb_np(x_np, y_np, self.x_grid, self.y_grid, self.zb_y_grad)
        zbx = torch.tensor(zbx_np, dtype=x.dtype, device=x.device).reshape(-1, 1)
        zby = torch.tensor(zby_np, dtype=x.dtype, device=x.device).reshape(-1, 1)
        return zbx, zby


def pinn_residuals(model, x, y, t, topo, rainfall_rate=0.0):
    """
    Résidus des équations SWE avec pluie
    """
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    h, u, v = model(x, y, t)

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

    h_t = grad(h, t)
    hu_t = grad(h * u, t)
    hv_t = grad(h * v, t)
    hu_x = grad(h * u, x)
    hv_y = grad(h * v, y)
    flux_ux = grad(h * u * u + 0.5 * g * h * h, x)
    flux_uy = grad(h * u * v, y)
    flux_vx = grad(h * u * v, x)
    flux_vy = grad(h * v * v + 0.5 * g * h * h, y)

    zb_x, zb_y = topo.get_zb_grad(x, y)

    # Terme source : pluie (m/s)
    R = rainfall_rate * torch.ones_like(h)

    # Équations avec pluie
    res_mass = h_t + hu_x + hv_y - R
    res_mom_x = hu_t + flux_ux + flux_uy + g * h * zb_x
    res_mom_y = hv_t + flux_vx + flux_vy + g * h * zb_y

    return res_mass, res_mom_x, res_mom_y


def train_pinn_algiers(epochs=5000, n_colloc=1200, lr=1e-3, device="cuda"):
    topo = Topography(downsample=10)
    print(f"\n📍 Topographie chargée:")
    print(f"   X: [{topo.x_min/1000:.1f}, {topo.x_max/1000:.1f}] km")
    print(f"   Y: [{topo.y_min/1000:.1f}, {topo.y_max/1000:.1f}] km")
    
    model = ShallowWaterPINN(hidden=96, layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=500, factor=0.5)

    X_MIN, X_MAX = topo.x_min, topo.x_max
    Y_MIN, Y_MAX = topo.y_min, topo.y_max
    T_MAX = 14400.
    
    # Paramètres de pluie (40-80 mm/h)
    RAIN_MIN = 1.1e-5
    RAIN_MAX = 2.2e-5
    
    losses = []

    print("\n" + "=" * 60)
    print("PINN Shallow Water 2D - V4 avec entrée d'eau en amont")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Domaine: {int((X_MAX-X_MIN)/1000)}km × {int((Y_MAX-Y_MIN)/1000)}km")
    print(f"Points collocation: {n_colloc}")
    print(f"Epochs: {epochs}")
    print(f"Pluie: {RAIN_MIN*3600*1000:.0f}-{RAIN_MAX*3600*1000:.0f} mm/h")
    print("=" * 60)

    # Pré-calcul des constantes pour la pluie
    x_center = (X_MIN + X_MAX) / 2
    y_center = (Y_MIN + Y_MAX) / 2
    max_dist_val = ((X_MAX - X_MIN) / 2)**2 + ((Y_MAX - Y_MIN) / 2)**2
    max_dist = torch.sqrt(torch.tensor(max_dist_val, device=device))

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        x = (torch.rand(n_colloc, 1) * (X_MAX - X_MIN) + X_MIN).to(device)
        y = (torch.rand(n_colloc, 1) * (Y_MAX - Y_MIN) + Y_MIN).to(device)
        t = (torch.rand(n_colloc, 1) * T_MAX).to(device)
        
        # Pluie variable
        dist_center = torch.sqrt((x - x_center)**2 + (y - y_center)**2)
        rain_factor = 1.0 - 0.5 * (dist_center / max_dist)
        time_factor = torch.sin(t / T_MAX * torch.pi)
        rainfall_rate = (RAIN_MIN + (RAIN_MAX - RAIN_MIN) * rain_factor) * (0.5 + 0.5 * time_factor)

        r_mass, r_mom_x, r_mom_y = pinn_residuals(model, x, y, t, topo, rainfall_rate)
        loss_pde = (r_mass**2 + r_mom_x**2 + r_mom_y**2).mean()

        # ─── Condition initiale ──────────────────────────
        n_ic = 250
        x0 = (torch.rand(n_ic, 1) * (X_MAX - X_MIN) + X_MIN).to(device)
        y0 = (torch.rand(n_ic, 1) * (Y_MAX - Y_MIN) + Y_MIN).to(device)
        t0 = torch.zeros(n_ic, 1).to(device)
        h0, u0, v0 = model(x0, y0, t0)
        loss_ic = ((h0 - 0.5)**2 + u0**2 + v0**2).mean()

        # ─── Conditions aux bords ────────────────────────
        n_bc = 200
        n_quarter = n_bc // 4
        n_half = n_bc - 2 * n_quarter

        x_bc = torch.cat([
            torch.zeros(n_quarter, 1) + X_MIN,
            torch.full((n_quarter, 1), X_MAX),
            torch.rand(n_half, 1) * (X_MAX - X_MIN) + X_MIN,
        ]).to(device)

        y_bc = torch.cat([
            torch.rand(n_half, 1) * (Y_MAX - Y_MIN) + Y_MIN,
            torch.zeros(n_quarter, 1) + Y_MIN,
            torch.full((n_quarter, 1), Y_MAX),
        ]).to(device)

        t_bc = (torch.rand(n_bc, 1) * T_MAX).to(device)

        h_bc, u_bc, v_bc = model(x_bc, y_bc, t_bc)
        loss_bc = ((h_bc - 1.0)**2 + u_bc**2 + v_bc**2).mean()

        # ─── ✅ NOUVEAU : Entrée d'eau en amont ──────────
        n_inflow = 100
        x_in = torch.full((n_inflow, 1), X_MIN).to(device)  # Bord gauche
        y_in = (torch.rand(n_inflow, 1) * (Y_MAX - Y_MIN) + Y_MIN).to(device)
        t_in = (torch.rand(n_inflow, 1) * T_MAX).to(device)

        h_in, u_in, v_in = model(x_in, y_in, t_in)
        # Hauteur d'eau entrante : 0.5 + 0.5 * sin(t/T_MAX * pi)
        h_target = 0.5 + 0.5 * torch.sin(t_in / T_MAX * torch.pi)
        u_target = 0.3 + 0.3 * torch.sin(t_in / T_MAX * torch.pi)  # Vitesse d'entrée
        loss_inflow = ((h_in - h_target)**2 + (u_in - u_target)**2 + v_in**2).mean()

        # ─── Loss totale ──────────────────────────────────
        loss = loss_pde + 10.0 * loss_ic + 5.0 * loss_bc + 3.0 * loss_inflow

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step(loss)

        losses.append(loss.item())

        if epoch % 500 == 0:
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"Ep {epoch:5d} | Loss={loss.item():.4f} | "
                  f"PDE={loss_pde.item():.4f} | IC={loss_ic.item():.4f} | "
                  f"BC={loss_bc.item():.4f} | Inflow={loss_inflow.item():.4f}")

    return model, losses, topo


def visualize_results(model, losses, topo, device="cuda"):
    model.eval()
    X_MIN, X_MAX = topo.x_min, topo.x_max
    Y_MIN, Y_MAX = topo.y_min, topo.y_max
    n_points = 80
    
    x_vis = torch.linspace(X_MIN, X_MAX, n_points, device=device)
    y_vis = torch.linspace(Y_MIN, Y_MAX, n_points, device=device)
    X, Y = torch.meshgrid(x_vis, y_vis, indexing='ij')
    
    x_grid = X.reshape(-1, 1)
    y_grid = Y.reshape(-1, 1)
    t_grid = torch.full_like(x_grid, 3600.0)
    
    with torch.no_grad():
        h, u, v = model(x_grid, y_grid, t_grid)
    h = h.reshape(n_points, n_points).cpu().numpy()
    
    x_flat = X.reshape(-1).cpu().numpy()
    y_flat = Y.reshape(-1).cpu().numpy()
    zb_flat = get_zb_np(x_flat, y_flat, topo.x_grid, topo.y_grid, topo.dem)
    zb_np = zb_flat.reshape(n_points, n_points)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    im0 = axes[0,0].imshow(zb_np, extent=[X_MIN/1000, X_MAX/1000, Y_MIN/1000, Y_MAX/1000],
                           origin='lower', cmap='terrain')
    axes[0,0].set_title(f'Topographie Algiers (m)\nMin={zb_np.min():.1f}, Max={zb_np.max():.1f}')
    axes[0,0].set_xlabel('X (km)'); axes[0,0].set_ylabel('Y (km)')
    plt.colorbar(im0, ax=axes[0,0])
    
    im1 = axes[0,1].imshow(h, extent=[X_MIN/1000, X_MAX/1000, Y_MIN/1000, Y_MAX/1000],
                           origin='lower', cmap='Blues')
    axes[0,1].set_title(f'Hauteur d\'eau h (m) à t=1h\nMax={h.max():.2f}m')
    axes[0,1].set_xlabel('X (km)'); axes[0,1].set_ylabel('Y (km)')
    plt.colorbar(im1, ax=axes[0,1])
    
    axes[1,0].semilogy(losses)
    axes[1,0].set_xlabel('Itération')
    axes[1,0].set_ylabel('Loss')
    axes[1,0].set_title('Convergence PINN V4')
    axes[1,0].grid(True)
    
    axes[1,1].plot(losses[-200:])
    axes[1,1].set_xlabel('Itération (dernières 200)')
    axes[1,1].set_ylabel('Loss')
    axes[1,1].set_title('Convergence finale')
    axes[1,1].grid(True)
    
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig('outputs/pinn_shallow_water_algiers_v4.png', dpi=150)
    plt.close()
    print("✅ Figure: outputs/pinn_shallow_water_algiers_v4.png")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    model, losses, topo = train_pinn_algiers(
        epochs=5000,
        n_colloc=1200,
        lr=1e-3,
        device=device
    )
    
    visualize_results(model, losses, topo, device=device)
    
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pinn_shallow_water_algiers_v4.pt")
    print("\n✅ Modèle sauvegardé: checkpoints/pinn_shallow_water_algiers_v4.pt")
    print(f"Loss finale: {losses[-1]:.6f}")