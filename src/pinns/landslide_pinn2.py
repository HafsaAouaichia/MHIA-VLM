"""
landslide_pinn2.py
PINN Landslide — Modèle mécanique 2D amélioré
Basé sur TDD section 3.5.3
Équations : consolidation Terzaghi + Mohr-Coulomb
Optimisé pour RTX 3060 6GB
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import gc
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

G = 9.81
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LandslidePINN(nn.Module):
    """
    PINN pour glissements de terrain - Version améliorée
    Sorties : p (pression), u (dépl. horizontal), w (dépl. vertical), FS
    """
    def __init__(self, hidden=128, layers=6):
        super().__init__()
        # Réseau plus profond pour meilleure convergence
        nets = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(layers - 2):
            nets += [nn.Linear(hidden, hidden), nn.Tanh()]
        nets += [nn.Linear(hidden, 4)]
        self.net = nn.Sequential(*nets)
        
        # Initialisation améliorée
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        inp = torch.cat([x, y, t], dim=1)
        out = self.net(inp)
        
        # Contraintes physiques
        p = torch.exp(out[:, 0:1]) * 1000          # Pression > 0 (Pa)
        u = torch.tanh(out[:, 1:2]) * 0.5          # Déplacement horizontal max 0.5m
        w = torch.tanh(out[:, 2:3]) * 0.5          # Déplacement vertical max 0.5m
        FS = torch.sigmoid(out[:, 3:4]) * 2.5 + 0.5  # FS ∈ [0.5, 3.0]
        
        return p, u, w, FS


def slope_geometry(x, y):
    """
    Topographie réaliste du Tell Atlas
    """
    # Pente moyenne 20° (plus réaliste)
    alpha_mean = torch.deg2rad(torch.tensor(20.0, device=x.device))
    
    # Variations topographiques
    x_km = x / 1000
    y_km = y / 1000
    alpha_var = 0.08 * torch.sin(x_km * 1.5) * torch.cos(y_km * 2.0)
    alpha_var += 0.05 * torch.sin(x_km * 5.0) * torch.cos(y_km * 3.0)
    
    # Colline centrale
    hill = 0.05 * torch.exp(-((x_km - 2.5)**2 + (y_km - 1.5)**2) / 4)
    
    return alpha_mean + alpha_var + hill


def compute_landslide_residuals(model, x, y, t):
    """
    Résidus des équations mécaniques
    """
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    p, u, w, FS = model(x, y, t)

    def grad(f, var):
        return torch.autograd.grad(
            f, var,
            grad_outputs=torch.ones_like(f),
            create_graph=True, retain_graph=True
        )[0]

    # Paramètres géotechniques (Tell Atlas)
    Cv = 5e-5        # Coefficient consolidation (m²/s) - réduit pour stabilité
    c = 8000         # Cohésion (Pa) - augmenté pour sol rocheux
    phi = torch.deg2rad(torch.tensor(25.0, device=x.device))
    rho = 2000       # Densité (kg/m³)
    H = 8.0          # Épaisseur couche instable (m)

    # 1. Consolidation (diffusion pression)
    p_t = grad(p, t)
    p_x = grad(p, x)
    p_xx = grad(p_x, x)
    p_y = grad(p, y)
    p_yy = grad(p_y, y)
    
    # Clamping pour éviter explosion
    p_t = torch.clamp(p_t, -1e4, 1e4)
    p_xx = torch.clamp(p_xx, -1e6, 1e6)
    p_yy = torch.clamp(p_yy, -1e6, 1e6)
    
    R_cons = p_t - Cv * (p_xx + p_yy)

    # 2. Équilibre des déplacements (quasi-statique)
    alpha = slope_geometry(x, y)
    
    # Force motrice (gravité - pression de pore)
    F_drive = rho * G * H * torch.sin(alpha) - p * torch.sin(alpha) * 0.5
    
    u_t = grad(u, t)
    u_tt = grad(u_t, t)
    u_tt = torch.clamp(u_tt, -1e2, 1e2)
    
    R_disp = u_tt - F_drive / (rho * H + 1e-6)

    # 3. Mohr-Coulomb pour FS
    sigma_n = rho * G * H * torch.cos(alpha)        # Contrainte normale
    tau = rho * G * H * torch.sin(alpha) + 1e-6     # Contrainte cisaillement
    
    FS_mc = (c + (sigma_n - p) * torch.tan(phi)) / tau
    FS_mc = torch.clamp(FS_mc, 0.5, 3.0)
    
    R_safe = FS - FS_mc

    # Normalisation des résidus pour échelles équilibrées
    R_cons = R_cons / 1e5
    R_disp = R_disp / 1e2
    R_safe = R_safe / 1.0

    return R_cons, R_disp, R_safe


def train_landslide_pinn(epochs=4000, n_colloc=1000, lr=1e-3):
    """
    Entraînement avec early stopping et learning rate adaptatif
    """
    model = LandslidePINN(hidden=128, layers=6).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=500, factor=0.5 
    )

    X_MAX, Y_MAX, T_MAX = 5000., 3000., 86400.

    losses = []
    losses_pde = []
    losses_ic = []
    losses_bc = []
    
    best_loss = float('inf')
    patience_counter = 0
    best_state = None

    print("=" * 70)
    print("PINN Landslide — Modèle Mécanique 2D (Amélioré)")
    print("=" * 70)
    print(f"Device     : {DEVICE}")
    print(f"Domaine    : {X_MAX/1000:.0f}km × {Y_MAX/1000:.0f}km × 24h")
    print(f"Epochs     : {epochs} | Colloc: {n_colloc}")
    print(f"Paramètres : {sum(p.numel() for p in model.parameters()):,}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        # Points de collocation
        n_pde = n_colloc
        x = (torch.rand(n_pde, 1) * X_MAX).to(DEVICE)
        y = (torch.rand(n_pde, 1) * Y_MAX).to(DEVICE)
        t = (torch.rand(n_pde, 1) * T_MAX).to(DEVICE)

        # Résidus PDE
        R_cons, R_disp, R_safe = compute_landslide_residuals(model, x, y, t)
        loss_pde = (R_cons**2 + R_disp**2 + R_safe**2).mean()

        # Condition initiale (t=0)
        n_ic = 200
        x0 = (torch.rand(n_ic, 1) * X_MAX).to(DEVICE)
        y0 = (torch.rand(n_ic, 1) * Y_MAX).to(DEVICE)
        t0 = torch.zeros(n_ic, 1).to(DEVICE)
        p0, u0, w0, FS0 = model(x0, y0, t0)
        
        p_init = 1500.0  # Pression initiale (Pa) - sol sec
        loss_ic = ((p0 - p_init)**2 / 1e6 + (FS0 - 1.5)**2).mean()

        # Condition limite (pluie en surface)
        n_bc = 200
        x_bc = (torch.rand(n_bc, 1) * X_MAX).to(DEVICE)
        y_bc = torch.full((n_bc, 1), Y_MAX).to(DEVICE)
        t_bc = (torch.rand(n_bc, 1) * T_MAX).to(DEVICE)
        p_bc, u_bc, w_bc, _ = model(x_bc, y_bc, t_bc)
        
        # Pluie progressive (sinusoïdale)
        p_rain = 5000.0 + 3000.0 * torch.sin(t_bc / T_MAX * np.pi)
        loss_bc = ((p_bc - p_rain)**2 / 1e6).mean()

        # Loss totale (pondérations équilibrées)
        loss = loss_pde + 10.0 * loss_ic + 5.0 * loss_bc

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

        # Nettoyage mémoire
        if epoch % 500 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        # Affichage
        if epoch % 500 == 0 or epoch == 1:
            print(f"Ep {epoch:5d} | Loss={loss.item():.4f} | "
                  f"PDE={loss_pde.item():.4f} | IC={loss_ic.item():.4f} | BC={loss_bc.item():.4f} | LR={optimizer.param_groups[0]['lr']:.2e}")

    # Restaurer le meilleur modèle
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✅ Meilleur modèle restauré (loss={best_loss:.4f})")

    return model, losses, losses_pde, losses_ic, losses_bc


def visualize_landslide(model, losses, losses_pde, losses_ic, losses_bc):
    """
    Visualisation améliorée avec 6 sous-figures
    """
    model.eval()
    X_MAX, Y_MAX = 5000., 3000.
    N = 100  # Meilleure résolution

    x_ = torch.linspace(0, X_MAX, N, device=DEVICE)
    y_ = torch.linspace(0, Y_MAX, N, device=DEVICE)
    XX, YY = torch.meshgrid(x_, y_, indexing='ij')
    x_g = XX.reshape(-1, 1)
    y_g = YY.reshape(-1, 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        "PINN Landslide — Mécanique des sols\nTell Atlas, Algérie",
        fontsize=16, fontweight='bold'
    )

    times = [(0, "t = 0h (début pluie)"), 
             (43200, "t = 12h (pluie intense)"), 
             (86400, "t = 24h (fin pluie)")]

    for col, (t_val, t_label) in enumerate(times):
        t_g = torch.full_like(x_g, t_val)
        with torch.no_grad():
            p, u, w, FS = model(x_g, y_g, t_g)

        p_np = p.cpu().numpy().reshape(N, N) / 1000  # kPa
        FS_np = FS.cpu().numpy().reshape(N, N)

        # Pression de pore
        im0 = axes[0, col].imshow(
            p_np.T, origin='lower',
            extent=[0, X_MAX/1000, 0, Y_MAX/1000],
            cmap='YlOrRd', vmin=0, vmax=12
        )
        axes[0, col].set_title(f"Pression interstitielle (kPa)\n{t_label}", fontsize=11)
        axes[0, col].set_xlabel("x (km)")
        axes[0, col].set_ylabel("y (km)")
        plt.colorbar(im0, ax=axes[0, col])

        # Facteur de sécurité
        im1 = axes[1, col].imshow(
            FS_np.T, origin='lower',
            extent=[0, X_MAX/1000, 0, Y_MAX/1000],
            cmap='RdYlGn', vmin=0.5, vmax=2.5
        )
        
        # Contour FS=1 (limite de rupture)
        x_arr = np.linspace(0, X_MAX/1000, N)
        y_arr = np.linspace(0, Y_MAX/1000, N)
        axes[1, col].contour(
            x_arr, y_arr, FS_np.T,
            levels=[1.0], colors='red', linewidths=2, linestyles='dashed'
        )
        axes[1, col].set_title(f"Facteur de sécurité FS\n{t_label} (rouge = FS<1)", fontsize=11)
        axes[1, col].set_xlabel("x (km)")
        axes[1, col].set_ylabel("y (km)")
        plt.colorbar(im1, ax=axes[1, col], label='FS')

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/pinn_landslide.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Figure sauvegardée: outputs/pinn_landslide.png")


def plot_convergence(losses, losses_pde, losses_ic, losses_bc):
    """
    Visualisation de la convergence
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Loss totale
    axes[0].semilogy(losses)
    axes[0].set_xlabel('Itération')
    axes[0].set_ylabel('Loss totale')
    axes[0].set_title('Convergence PINN Landslide')
    axes[0].grid(True)
    
    # Composantes
    axes[1].semilogy(losses_pde, label='PDE')
    axes[1].semilogy(losses_ic, label='IC')
    axes[1].semilogy(losses_bc, label='BC')
    axes[1].set_xlabel('Itération')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Composantes de la loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig("outputs/pinn_landslide_convergence.png", dpi=150)
    plt.close()
    print("✅ Convergence sauvegardée: outputs/pinn_landslide_convergence.png")


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {vram:.1f} GB")
    
    start_time = datetime.now()
    
    # Entraînement (4000 epochs pour meilleure convergence)
    model, losses, losses_pde, losses_ic, losses_bc = train_landslide_pinn(
        epochs=4000,
        n_colloc=1000,
        lr=1e-3,
    )
    
    elapsed = (datetime.now() - start_time).total_seconds() / 60
    print(f"\n⏱️ Temps d'entraînement: {elapsed:.1f} minutes")
    
    # Visualisations
    visualize_landslide(model, losses, losses_pde, losses_ic, losses_bc)
    plot_convergence(losses, losses_pde, losses_ic, losses_bc)
    
    # Sauvegarde
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pinn_landslide_v2.pt")
    
    print(f"\n✅ Modèle sauvegardé: checkpoints/pinn_landslide_v2.pt")
    print(f"Loss finale : {losses[-1]:.4f}")
    print(f"Best loss   : {min(losses):.4f}")