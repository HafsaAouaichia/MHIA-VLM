# ============================================================
# PINN Shallow Water 2D - Version optimisée pour RTX 3060 6GB
# Basé sur votre code Kaggle qui converge bien
#shallow_water_pinn.py
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import gc

# Constantes
g = 9.81


class ShallowWaterPINN(nn.Module):
    """Réseau plus petit pour 6GB VRAM"""
    def __init__(self, hidden=96, layers=5):  # Réduit: 96 neurones, 5 couches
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
        h = torch.exp(out[:, 0:1]) + 0.01   # h > 0
        u = torch.tanh(out[:, 1:2]) * 5.0   # vitesse max 5 m/s
        v = torch.tanh(out[:, 2:3]) * 5.0
        return h, u, v


def topography(x, y):
    """Topographie synthétique (Tell Atlas + plaine côtière)"""
    # Pente générale nord→sud (y croissant vers le sud)
    slope = 0.002 * y
    # Relief sinusoïdal
    relief = 2.0 * torch.sin(x / 3000) * torch.cos(y / 2000)
    return slope + relief


def pinn_residuals(model, x, y, t):
    """Calcul des résidus des équations SWE"""
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    h, u, v = model(x, y, t)
    zb = topography(x, y)

    def grad(f, var):
        return torch.autograd.grad(
            f, var,
            grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True
        )[0]

    # Gradients topographie
    zb_x = grad(zb, x)
    zb_y = grad(zb, y)

    # Dérivées temporelles
    h_t = grad(h, t)
    hu_t = grad(h * u, t)
    hv_t = grad(h * v, t)

    # Flux masse
    hu_x = grad(h * u, x)
    hv_y = grad(h * v, y)

    # Flux momentum
    flux_ux = grad(h * u * u + 0.5 * g * h * h, x)
    flux_uy = grad(h * u * v, y)
    flux_vx = grad(h * u * v, x)
    flux_vy = grad(h * v * v + 0.5 * g * h * h, y)

    # Résidus
    res_mass = h_t + hu_x + hv_y
    res_mom_x = hu_t + flux_ux + flux_uy + g * h * zb_x
    res_mom_y = hv_t + flux_vx + flux_vy + g * h * zb_y

    return res_mass, res_mom_x, res_mom_y


def train_pinn_local(epochs=2000, n_colloc=1000, lr=1e-3, device="cuda"):
    """
    Version optimisée pour RTX 3060 6GB
    - moins de points de collocation
    - moins d'epochs
    - batch plus petit
    """
    model = ShallowWaterPINN(hidden=96, layers=5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=800, gamma=0.5)

    # Domaine adapté à Algiers
    X_MAX, Y_MAX, T_MAX = 30000., 30000., 3600.
    
    losses = []
    losses_pde = []
    losses_ic = []
    losses_bc = []

    print("=" * 60)
    print("PINN Shallow Water 2D - Version locale RTX 3060")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Domaine: {X_MAX/1000:.0f}km × {Y_MAX/1000:.0f}km × {T_MAX/3600:.0f}h")
    print(f"Points collocation: {n_colloc}")
    print(f"Epochs: {epochs}")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Points de collocation
        x = (torch.rand(n_colloc, 1) * X_MAX).to(device)
        y = (torch.rand(n_colloc, 1) * Y_MAX).to(device)
        t = (torch.rand(n_colloc, 1) * T_MAX).to(device)

        # Résidus PDE
        r_mass, r_mom_x, r_mom_y = pinn_residuals(model, x, y, t)
        loss_pde = (r_mass**2 + r_mom_x**2 + r_mom_y**2).mean()

        # Condition initiale (t=0) : eau au repos h=1m
        n_ic = 200
        x0 = (torch.rand(n_ic, 1) * X_MAX).to(device)
        y0 = (torch.rand(n_ic, 1) * Y_MAX).to(device)
        t0 = torch.zeros(n_ic, 1).to(device)
        h0, u0, v0 = model(x0, y0, t0)
        loss_ic = ((h0 - 1.0)**2 + u0**2 + v0**2).mean()

        # Conditions aux bords
        n_bc = 200
        x_bc = torch.cat([
            torch.zeros(n_bc//4, 1),
            torch.full((n_bc//4, 1), X_MAX),
            torch.rand(n_bc//2, 1) * X_MAX,
        ]).to(device)
        y_bc = torch.cat([
            torch.rand(n_bc//2, 1) * Y_MAX,
            torch.zeros(n_bc//4, 1),
            torch.full((n_bc//4, 1), Y_MAX),
        ]).to(device)
        t_bc = (torch.rand(n_bc, 1) * T_MAX).to(device)
        h_bc, u_bc, v_bc = model(x_bc, y_bc, t_bc)
        loss_bc = ((h_bc - 1.0)**2 + u_bc**2 + v_bc**2).mean()

        # Loss totale
        loss = loss_pde + 10.0 * loss_ic + 5.0 * loss_bc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        losses_pde.append(loss_pde.item())
        losses_ic.append(loss_ic.item())
        losses_bc.append(loss_bc.item())

        # Nettoyer mémoire périodiquement
        if epoch % 500 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        if epoch % 500 == 0 or epoch == 1:
            print(f"Ep {epoch:5d} | Loss={loss.item():.6f} | "
                  f"PDE={loss_pde.item():.6f} | IC={loss_ic.item():.6f} | BC={loss_bc.item():.6f}")

    return model, losses, losses_pde, losses_ic, losses_bc


def visualize_results(model, losses, losses_pde, losses_ic, losses_bc, device="cuda"):
    """Visualisation des résultats"""
    model.eval()
    
    X_MAX, Y_MAX = 30000., 30000.
    n_points = 80
    
    x_vis = torch.linspace(0, X_MAX, n_points, device=device)
    y_vis = torch.linspace(0, Y_MAX, n_points, device=device)
    
    X, Y = torch.meshgrid(x_vis, y_vis, indexing='ij')
    x_grid = X.reshape(-1, 1)
    y_grid = Y.reshape(-1, 1)
    t_grid = torch.full_like(x_grid, 1800.0)  # t=30min
    
    with torch.no_grad():
        h, u, v = model(x_grid, y_grid, t_grid)
    
    h = h.reshape(n_points, n_points).cpu().numpy()
    
    # Topographie
    x_topo = torch.linspace(0, X_MAX, n_points, device=device)
    y_topo = torch.linspace(0, Y_MAX, n_points, device=device)
    Xt, Yt = torch.meshgrid(x_topo, y_topo, indexing='ij')
    zb = topography(Xt.reshape(-1,1), Yt.reshape(-1,1))
    zb = zb.reshape(n_points, n_points).cpu().numpy()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Topographie
    im0 = axes[0,0].imshow(zb, extent=[0, X_MAX/1000, 0, Y_MAX/1000],
                           origin='lower', cmap='terrain')
    axes[0,0].set_xlabel('X (km)')
    axes[0,0].set_ylabel('Y (km)')
    axes[0,0].set_title(f'Topographie (m)\nMin={zb.min():.1f}, Max={zb.max():.1f}')
    plt.colorbar(im0, ax=axes[0,0])
    
    # Hauteur d'eau
    im1 = axes[0,1].imshow(h, extent=[0, X_MAX/1000, 0, Y_MAX/1000],
                           origin='lower', cmap='Blues')
    axes[0,1].set_xlabel('X (km)')
    axes[0,1].set_ylabel('Y (km)')
    axes[0,1].set_title(f'Hauteur d\'eau h (m) à t=30min\nMax={h.max():.2f}m')
    plt.colorbar(im1, ax=axes[0,1])
    
    # Loss totale
    axes[1,0].semilogy(losses)
    axes[1,0].set_xlabel('Itération')
    axes[1,0].set_ylabel('Loss')
    axes[1,0].set_title('Convergence PINN')
    axes[1,0].grid(True)
    
    # Composantes
    axes[1,1].semilogy(losses_pde, label='PDE')
    axes[1,1].semilogy(losses_ic, label='IC')
    axes[1,1].semilogy(losses_bc, label='BC')
    axes[1,1].set_xlabel('Itération')
    axes[1,1].set_ylabel('Loss')
    axes[1,1].set_title('Composantes de la loss')
    axes[1,1].legend()
    axes[1,1].grid(True)
    
    plt.tight_layout()
    
    # Sauvegarde
    os.makedirs("outputs", exist_ok=True)
    plt.savefig('outputs/pinn_shallow_water_2d.png', dpi=150)
    plt.show()
    print("✅ Figure sauvegardée: outputs/pinn_shallow_water_2d.png")


if __name__ == "__main__":
    # Détection device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {vram_gb:.1f} GB")
        if vram_gb < 8:
            print("⚠️ VRAM limitée, réglages optimisés...")
    
    # Entraînement (2000 epochs pour commencer)
    model, losses, losses_pde, losses_ic, losses_bc = train_pinn_local(
        epochs=2000,
        n_colloc=1000,  # Réduit pour 6GB
        lr=1e-3,
        device=device
    )
    
    # Visualisation
    visualize_results(model, losses, losses_pde, losses_ic, losses_bc, device=device)
    
    # Sauvegarde
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pinn_shallow_water_2d.pt")
    print("\n✅ Modèle sauvegardé: checkpoints/pinn_shallow_water_2d.pt")
    print(f"Loss finale: {losses[-1]:.6f}")