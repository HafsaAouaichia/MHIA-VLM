"""
visualize_all.py - Version corrigée avec Sen1Floods11
"""

import os
import sys
sys.path.insert(0, '.')

# ✅ SOLUTION OMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torch.nn.functional as F

from src.models.segformer_22ch import build_segformer_22ch
from src.data.dataset_flood_full import Sen1Floods11FullDataset

# ─── CONFIG ──────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("outputs/visualizations")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── FONCTIONS ──────────────────────────────────────────────────────

def infer_no_streamlit(model, patches, coords, shape, batch=32, thr=0.5):
    H, W = shape
    prob = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    
    with torch.no_grad():
        for i in range(0, len(patches), batch):
            x = torch.from_numpy(patches[i:i + batch]).float().to(DEVICE)
            lg = model(pixel_values=x).logits
            lg = F.interpolate(lg, (128, 128), mode="bilinear", align_corners=False)
            pr = torch.softmax(lg, dim=1)[:, 1].cpu().numpy()
            
            for j, (r, col) in enumerate(coords[i:i + batch]):
                prob[r:r + 128, col:col + 128] += pr[j]
                cnt[r:r + 128, col:col + 128] += 1
            
            if (i + batch) % 500 < batch:
                print(f"  {i + batch}/{len(patches)}", end="\r")
    
    cnt = np.where(cnt == 0, 1, cnt)
    prob = prob / cnt
    return prob, (prob > thr).astype(np.uint8)

def load_checkpoint(model, path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

def get_patch_visualization(patch):
    """Visualise un patch (22 canaux → RGB)"""
    rgb = patch[5:8, :, :].transpose(1, 2, 0)
    rgb = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-6), 0, 1)
    return rgb

def plot_dataset_stats(patches, masks, title="Dataset Statistics"):
    """Statistiques d'un dataset - VERSION CORRIGÉE"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    # 1. Moyennes par canal
    means = patches.mean(axis=(0, 2, 3))
    stds = patches.std(axis=(0, 2, 3))
    axes[0, 0].bar(range(22), means, yerr=stds, capsize=2, alpha=0.7)
    axes[0, 0].set_xlabel('Canal')
    axes[0, 0].set_ylabel('Moyenne')
    axes[0, 0].set_title('Moyenne par canal (±std)')
    
    # 2. Heatmap des corrélations
    sample = patches[:1000].reshape(1000, -1)[:, :22]
    corr = np.corrcoef(sample.T)
    im = axes[0, 1].imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 1].set_xlabel('Canal')
    axes[0, 1].set_ylabel('Canal')
    axes[0, 1].set_title('Corrélations entre canaux')
    plt.colorbar(im, ax=axes[0, 1])
    
    # 3. Distribution des masques
    if masks is not None:
        n_pos = (masks > 0).sum()
        n_total = masks.size
        axes[0, 2].pie([n_pos, n_total - n_pos], 
                       labels=[f'Positif\n{n_pos:,}', f'Négatif\n{n_total - n_pos:,}'],
                       colors=['red', 'lightgray'], autopct='%1.1f%%')
        axes[0, 2].set_title(f'Pixels\n{masks.sum():,} / {n_total:,}')
    else:
        axes[0, 2].text(0.5, 0.5, 'Pas de masque', ha='center', va='center')
        axes[0, 2].set_title('Distribution')
    
    # 4-6. Exemples de patches (CORRIGÉ: grille 1x3 pour la 2ème ligne)
    for i in range(3):
        idx = np.random.randint(0, len(patches))
        patch = patches[idx]
        rgb = get_patch_visualization(patch)
        axes[1, i].imshow(rgb)
        if masks is not None:
            mask = masks[idx]
            axes[1, i].imshow(mask, cmap='Reds', alpha=0.3, vmin=0, vmax=1)
        axes[1, i].set_title(f'Patch {idx}')
        axes[1, i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_inference_results(prob, mask, patches, title="Résultats"):
    """Visualise les résultats d'inférence"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    im1 = axes[0, 0].imshow(prob, cmap='hot', vmin=0, vmax=1)
    axes[0, 0].set_title(f'Probabilité max: {prob.max():.3f}')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0])
    
    axes[0, 1].imshow(mask, cmap='Reds', vmin=0, vmax=1)
    axes[0, 1].set_title(f'Détection: {mask.sum():,} pixels')
    axes[0, 1].axis('off')
    
    flat = prob.ravel()
    axes[0, 2].hist(flat[flat > 0.001], bins=50, color='blue', alpha=0.7)
    axes[0, 2].set_xlabel('Probabilité')
    axes[0, 2].set_ylabel('Fréquence')
    axes[0, 2].set_title('Distribution')
    axes[0, 2].axvline(0.5, color='red', linestyle='--', label='Seuil 0.5')
    axes[0, 2].legend()
    
    for i in range(3):
        idx = np.random.randint(0, len(patches))
        patch = patches[idx]
        rgb = get_patch_visualization(patch)
        axes[1, i].imshow(rgb)
        axes[1, i].set_title(f'Patch {idx}')
        axes[1, i].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def plot_comparison(prob_oct, mask_oct, prob_nov, mask_nov, title="Comparaison"):
    """Comparaison côte à côte"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    axes[0, 0].imshow(prob_oct, cmap='hot', vmin=0, vmax=1)
    axes[0, 0].set_title(f'Octobre - Prob max: {prob_oct.max():.3f}')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(mask_oct, cmap='Reds', vmin=0, vmax=1)
    axes[0, 1].set_title(f'Octobre - {mask_oct.sum():,} pixels')
    axes[0, 1].axis('off')
    
    flat_oct = prob_oct.ravel()
    axes[0, 2].hist(flat_oct[flat_oct > 0.001], bins=50, color='blue', alpha=0.7)
    axes[0, 2].set_xlabel('Probabilité')
    axes[0, 2].set_ylabel('Fréquence')
    axes[0, 2].set_title('Octobre - Distribution')
    
    axes[1, 0].imshow(prob_nov, cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title(f'Novembre - Prob max: {prob_nov.max():.3f}')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(mask_nov, cmap='Reds', vmin=0, vmax=1)
    axes[1, 1].set_title(f'Novembre - {mask_nov.sum():,} pixels')
    axes[1, 1].axis('off')
    
    flat_nov = prob_nov.ravel()
    axes[1, 2].hist(flat_nov[flat_nov > 0.001], bins=50, color='red', alpha=0.7)
    axes[1, 2].set_xlabel('Probabilité')
    axes[1, 2].set_ylabel('Fréquence')
    axes[1, 2].set_title('Novembre - Distribution')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def visualize_sen1floods11():
    """Visualisation du dataset Sen1Floods11"""
    print("\n📊 Visualisation Sen1Floods11...")
    
    try:
        ds = Sen1Floods11FullDataset("train")
        patches = []
        masks = []
        
        for i in range(min(100, len(ds))):
            img, mask = ds[i]
            patches.append(img.numpy())
            masks.append(mask.numpy())
        
        patches = np.array(patches)
        masks = np.array(masks)
        
        fig = plot_dataset_stats(patches, masks, "Sen1Floods11 - Dataset")
        fig.savefig(OUT_DIR / "sen1floods11_stats.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        print("   ✅ Sen1Floods11 stats")
        
        # Quelques exemples
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for i in range(8):
            idx = np.random.randint(0, len(patches))
            rgb = get_patch_visualization(patches[idx])
            r, c = i // 4, i % 4
            axes[r, c].imshow(rgb)
            axes[r, c].imshow(masks[idx], cmap='Reds', alpha=0.3, vmin=0, vmax=1)
            axes[r, c].set_title(f'Flood: {masks[idx].sum():,} px')
            axes[r, c].axis('off')
        plt.suptitle('Sen1Floods11 - Exemples de patches', fontsize=14, fontweight='bold')
        plt.tight_layout()
        fig.savefig(OUT_DIR / "sen1floods11_examples.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        print("   ✅ Sen1Floods11 exemples")
        
    except Exception as e:
        print(f"   ⚠️ Sen1Floods11 non disponible: {e}")

# ─── MAIN ────────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("  VISUALISATION COMPLÈTE MHIA-VLM")
    print("="*60)
    
    # 1. Charger les modèles
    print("\n📦 Chargement des modèles...")
    flood_model = build_segformer_22ch().to(DEVICE)
    ls_model = build_segformer_22ch().to(DEVICE)
    
    flood_model = load_checkpoint(flood_model, "outputs/best_segformer_flood_dropout.pt")
    ls_model = load_checkpoint(ls_model, "outputs/best_segformer_landslide_v2.pt")
    print("   ✅ Modèles chargés")
    
    # 2. Charger les données
    print("\n📁 Chargement des données...")
    
    alg_patches = np.load("data/algiers_patches/algiers_patches.npy")
    alg_coords = np.load("data/algiers_patches/algiers_coords.npy")
    alg_shape = (4442, 3583)
    print(f"   Algiers: {alg_patches.shape}")
    
    nov_patches = np.load("data/nov_patches/nov_patches.npy")
    nov_coords = np.load("data/nov_patches/nov_coords.npy")
    nov_shape = (4442, 3583)
    print(f"   Bologhine: {nov_patches.shape}")
    
    # 3. Inférence
    print("\n🔬 Inférence sur Algiers...")
    prob_flood_alg, mask_flood_alg = infer_no_streamlit(flood_model, alg_patches, alg_coords, alg_shape, thr=0.5)
    prob_ls_alg, mask_ls_alg = infer_no_streamlit(ls_model, alg_patches, alg_coords, alg_shape, thr=0.35)
    print(f"\n   Flood: {mask_flood_alg.sum():,} px, max={prob_flood_alg.max():.3f}")
    print(f"   Landslide: {mask_ls_alg.sum():,} px, max={prob_ls_alg.max():.3f}")
    
    print("\n🔬 Inférence sur Bologhine...")
    prob_flood_nov, mask_flood_nov = infer_no_streamlit(flood_model, nov_patches, nov_coords, nov_shape, thr=0.5)
    prob_ls_nov, mask_ls_nov = infer_no_streamlit(ls_model, nov_patches, nov_coords, nov_shape, thr=0.35)
    print(f"\n   Flood: {mask_flood_nov.sum():,} px, max={prob_flood_nov.max():.3f}")
    print(f"   Landslide: {mask_ls_nov.sum():,} px, max={prob_ls_nov.max():.3f}")
    
    # 4. Générer les visualisations
    print("\n📊 Génération des visualisations...")
    
    # Algiers stats
    fig = plot_dataset_stats(alg_patches, None, "Algiers - Octobre 2021")
    fig.savefig(OUT_DIR / "algiers_stats.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Algiers stats")
    
    # Bologhine stats
    fig = plot_dataset_stats(nov_patches, None, "Bologhine - Novembre 2021")
    fig.savefig(OUT_DIR / "bologhine_stats.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Bologhine stats")
    
    # Flood - Algiers
    fig = plot_inference_results(prob_flood_alg, mask_flood_alg, alg_patches, 
                                  "Flood - Algiers (Octobre 2021)")
    fig.savefig(OUT_DIR / "flood_algiers_results.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Flood Algiers")
    
    # Landslide - Algiers
    fig = plot_inference_results(prob_ls_alg, mask_ls_alg, alg_patches,
                                   "Landslide - Algiers (Octobre 2021)")
    fig.savefig(OUT_DIR / "landslide_algiers_results.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Landslide Algiers")
    
    # Flood - Bologhine
    fig = plot_inference_results(prob_flood_nov, mask_flood_nov, nov_patches,
                                  "Flood - Bologhine (Novembre 2021)")
    fig.savefig(OUT_DIR / "flood_bologhine_results.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Flood Bologhine")
    
    # Landslide - Bologhine
    fig = plot_inference_results(prob_ls_nov, mask_ls_nov, nov_patches,
                                  "Landslide - Bologhine (Novembre 2021)")
    fig.savefig(OUT_DIR / "landslide_bologhine_results.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Landslide Bologhine")
    
    # Comparaison Flood
    fig = plot_comparison(prob_flood_alg, mask_flood_alg, 
                          prob_flood_nov, mask_flood_nov,
                          "Flood - Comparaison Octobre vs Novembre")
    fig.savefig(OUT_DIR / "flood_comparison_oct_nov.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Flood comparison")
    
    # Comparaison Landslide
    fig = plot_comparison(prob_ls_alg, mask_ls_alg,
                          prob_ls_nov, mask_ls_nov,
                          "Landslide - Comparaison Octobre vs Novembre")
    fig.savefig(OUT_DIR / "landslide_comparison_oct_nov.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("   ✅ Landslide comparison")
    
    # 5. Sen1Floods11
    visualize_sen1floods11()
    
    print("\n" + "="*60)
    print(f"  ✅ VISUALISATIONS SAUVEGARDÉES DANS {OUT_DIR}")
    print("="*60)
    
    print("\n📋 Fichiers générés:")
    for f in sorted(OUT_DIR.glob("*.png")):
        size = f.stat().st_size / 1024
        print(f"   {f.name} ({size:.1f} KB)")

if __name__ == "__main__":
    main()