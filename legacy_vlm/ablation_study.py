"""
Ablation Study — MHIA-VLM
Compare les 4 variantes du modèle pour quantifier
l'apport de chaque modalité
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os

# ── Résultats déjà obtenus ─────────────────────────────────
# Ces valeurs viennent de vos runs wandb

RESULTS = {
    # Flood detection — Sen1Floods11
    "Flood-SAR\n(2ch SAR only)": {
        "test_iou":  0.609,
        "test_f1":   0.757,
        "channels":  2,
        "modalities": ["SAR"],
        "dataset":   "Sen1Floods11",
        "color":     "#5B8DB8",
    },
    "Flood-Full\n(22ch S1+S2+terrain)": {
        "test_iou":  0.787,
        "test_f1":   0.881,
        "channels":  22,
        "modalities": ["SAR", "Optical", "Indices", "Terrain"],
        "dataset":   "Sen1Floods11",
        "color":     "#2E5FA3",
    },
    # Landslide detection
    "Landslide-S12\n(22ch Sen12LS)": {
        "test_iou":  0.007,
        "test_f1":   0.013,
        "channels":  22,
        "modalities": ["SAR", "Optical", "Terrain"],
        "dataset":   "Sen12Landslides",
        "color":     "#E8956D",
    },
    "Landslide-L4S\n(22ch L4Sense)": {
        "test_iou":  0.360,
        "test_f1":   0.529,
        "channels":  22,
        "modalities": ["SAR", "Optical", "Slope"],
        "dataset":   "Landslide4Sense",
        "color":     "#C0392B",
    },
}

def plot_ablation_iou():
    """Figure 1 — Comparaison IoU par modèle"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(
        "Ablation Study — MHIA-VLM\nImpact des modalités sur la performance",
        fontsize=14, fontweight='bold'
    )

    # ── Subplot 1 : IoU bar chart ──────────────────────────
    names  = list(RESULTS.keys())
    ious   = [RESULTS[n]["test_iou"] for n in names]
    f1s    = [RESULTS[n]["test_f1"]  for n in names]
    colors = [RESULTS[n]["color"]    for n in names]

    x = np.arange(len(names))
    w = 0.35

    bars1 = axes[0].bar(x - w/2, ious, w, label='IoU',  color=colors, alpha=0.9)
    bars2 = axes[0].bar(x + w/2, f1s,  w, label='F1',   color=colors, alpha=0.5,
                        edgecolor='black', linewidth=0.8)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=9)
    axes[0].set_ylabel("Score", fontsize=11)
    axes[0].set_title("IoU et F1 par variante", fontsize=11)
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(fontsize=10)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.4, label='Baseline 0.5')

    # Valeurs sur les barres
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., h + 0.01,
                     f'{h:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # ── Subplot 2 : Contribution des modalités ─────────────
    # Delta IoU entre variantes
    contributions = {
        "SAR seul\n(baseline)":          0.609,
        "+ Optique S2\n(+indices)":       0.787 - 0.609,
        "+ Terrain\n(slope,TWI,curv)":    0.0,    # inclus dans 22ch
        "Landslide\n(L4S vs S12)":        0.360 - 0.007,
    }

    labels = list(contributions.keys())
    values = list(contributions.values())
    bar_colors = ['#2E5FA3', '#27AE60', '#8E44AD', '#E67E22']

    bars = axes[1].bar(labels, values, color=bar_colors, alpha=0.85,
                       edgecolor='black', linewidth=0.8)
    axes[1].set_ylabel("IoU / ΔIoU", fontsize=11)
    axes[1].set_title("Contribution de chaque composante", fontsize=11)
    axes[1].grid(axis='y', alpha=0.3)

    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., h + 0.005,
                     f'+{h:.3f}' if h > 0 else f'{h:.3f}',
                     ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    os.makedirs("outputs/results", exist_ok=True)
    plt.savefig("outputs/results/ablation_study.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Figure sauvegardée: outputs/results/ablation_study.png")


def print_ablation_table():
    """Tableau récapitulatif pour votre rapport"""
    print("\n" + "=" * 75)
    print("ABLATION STUDY — MHIA-VLM")
    print("=" * 75)
    print(f"{'Modèle':35s} {'Dataset':18s} {'Ch':>4} {'IoU':>7} {'F1':>7}")
    print("-" * 75)

    for name, res in RESULTS.items():
        clean_name = name.replace('\n', ' ')
        print(f"{clean_name:35s} {res['dataset']:18s} "
              f"{res['channels']:>4d} {res['test_iou']:>7.4f} {res['test_f1']:>7.4f}")

    print("-" * 75)
    print("\nContribution fusion multimodale (Flood) :")
    delta = RESULTS["Flood-Full\n(22ch S1+S2+terrain)"]["test_iou"] - \
            RESULTS["Flood-SAR\n(2ch SAR only)"]["test_iou"]
    print(f"  SAR seul → Fusion 22ch : +{delta:.3f} IoU (+{delta*100:.1f} pts)")

    print("\nImpact du dataset (Landslide) :")
    delta2 = RESULTS["Landslide-L4S\n(22ch L4Sense)"]["test_iou"] - \
             RESULTS["Landslide-S12\n(22ch Sen12LS)"]["test_iou"]
    print(f"  Sen12Landslides → L4Sense : +{delta2:.3f} IoU (+{delta2*100:.1f} pts)")
    print("=" * 75)


def save_results_json():
    """Sauvegarder tous les résultats en JSON"""
    results_clean = {}
    for name, res in RESULTS.items():
        clean = name.replace('\n', ' ')
        results_clean[clean] = {
            "test_iou":   res["test_iou"],
            "test_f1":    res["test_f1"],
            "channels":   res["channels"],
            "modalities": res["modalities"],
            "dataset":    res["dataset"],
        }

    out_path = "outputs/results/ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(results_clean, f, indent=2)
    print(f"✅ JSON sauvegardé: {out_path}")


if __name__ == "__main__":
    print_ablation_table()
    plot_ablation_iou()
    save_results_json()