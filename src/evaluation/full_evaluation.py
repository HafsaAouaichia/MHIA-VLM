"""
Évaluation complète MHIA-VLM — Section 3.9
- ECE (Expected Calibration Error)
- Modality Degradation (ΔIoU)
- Comparison with baselines
"""
import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
import numpy as np
import json
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.models.segformer_22ch import build_segformer_22ch
from src.data.dataset_l4s_22ch import L4S22Dataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── ECE ────────────────────────────────────────────────────
def compute_ece(probs, labels, n_bins=10):
    """
    Expected Calibration Error
    probs  : (N,) probabilités prédites pour classe 1
    labels : (N,) labels binaires {0,1}
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(probs)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i+1]
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        ece += (mask.sum() / total) * abs(conf - acc)

    return ece


def evaluate_ece(model_path, dataset, n_samples=500):
    model = build_segformer_22ch().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    all_probs = []
    all_labels = []
    count = 0

    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits = model(pixel_values=imgs).logits
            logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                      mode='bilinear', align_corners=False)
            probs = torch.softmax(logits_up, dim=1)[:, 1]
            all_probs.append(probs.cpu().flatten())
            all_labels.append(masks.cpu().flatten())
            count += imgs.shape[0]
            if count >= n_samples:
                break

    all_probs = torch.cat(all_probs).numpy()
    all_labels = torch.cat(all_labels).numpy()
    ece = compute_ece(all_probs, all_labels)
    return ece, all_probs, all_labels


# ── Modality Degradation ───────────────────────────────────
def evaluate_with_zeroed_channels(model_path, dataset, channels_to_zero):
    """Évalue le modèle en mettant à zéro certains canaux"""
    model = build_segformer_22ch().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    all_tp = all_fp = all_fn = 0

    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

            imgs_mod = imgs.clone()
            for c in channels_to_zero:
                imgs_mod[:, c, :, :] = 0.0

            logits = model(pixel_values=imgs_mod).logits
            logits_up = F.interpolate(logits, size=masks.shape[-2:],
                                      mode='bilinear', align_corners=False)
            preds = logits_up.argmax(dim=1)

            all_tp += ((preds == 1) & (masks == 1)).sum().item()
            all_fp += ((preds == 1) & (masks == 0)).sum().item()
            all_fn += ((preds == 0) & (masks == 1)).sum().item()

    iou = all_tp / (all_tp + all_fp + all_fn + 1e-6)
    return iou


def modality_degradation_study(model_path, dataset):
    """Teste l'impact de chaque groupe de canaux"""
    print("\nModality Degradation Study...")
    print("-" * 50)

    iou_full = evaluate_with_zeroed_channels(model_path, dataset, [])
    print(f"Full 22ch (référence)     : IoU={iou_full:.4f}")

    results = {"full_22ch": iou_full}

    # Sans SAR
    iou_no_sar = evaluate_with_zeroed_channels(model_path, dataset, [0, 1, 2, 3, 4])
    print(f"Sans SAR      (ch 0-4)    : IoU={iou_no_sar:.4f}  ΔIoU={iou_full - iou_no_sar:.4f}")
    results["no_sar"] = iou_no_sar

    # Sans optique
    iou_no_opt = evaluate_with_zeroed_channels(model_path, dataset, [5, 6, 7, 8, 9, 10])
    print(f"Sans Optique  (ch 5-10)   : IoU={iou_no_opt:.4f}  ΔIoU={iou_full - iou_no_opt:.4f}")
    results["no_optical"] = iou_no_opt

    # Sans indices
    iou_no_idx = evaluate_with_zeroed_channels(model_path, dataset, [11, 12, 13, 14, 15, 16, 17])
    print(f"Sans Indices  (ch 11-17)  : IoU={iou_no_idx:.4f}  ΔIoU={iou_full - iou_no_idx:.4f}")
    results["no_indices"] = iou_no_idx

    # Sans terrain
    iou_no_ter = evaluate_with_zeroed_channels(model_path, dataset, [18, 19, 20, 21])
    print(f"Sans Terrain  (ch 18-21)  : IoU={iou_no_ter:.4f}  ΔIoU={iou_full - iou_no_ter:.4f}")
    results["no_terrain"] = iou_no_ter

    return results


# ── Calibration plot (CORRIGÉE) ────────────────────────────
def plot_calibration(probs, labels, model_name, out_path):
    """Version corrigée : utilise numpy directement"""
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2

    accs, confs = [], []
    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i+1])
        if mask.sum() == 0:
            accs.append(0)
            confs.append(bin_mids[i])
            continue
        # CORRECTION : utilisation directe de numpy (pas de .float())
        accs.append(labels[mask].mean())
        confs.append(probs[mask].mean())

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', linewidth=2)
    ax.plot(confs, accs, 'ro-', markersize=6, label='Calibration curve')
    ax.fill_between(bin_edges[:-1], 0, accs, alpha=0.3, color='blue')
    ax.set_xlabel("Confidence", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"Calibration — {model_name}", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"✅ Calibration plot: {out_path}")


# ── Main ────────────────────────────────────────────────────
def main():
    os.makedirs("outputs/results", exist_ok=True)

    print("=" * 60)
    print("ÉVALUATION COMPLÈTE — MHIA-VLM")
    print("=" * 60)

    # ── 1. ECE sur Flood-Full ──────────────────────────────
    print("\n1. ECE — Flood-Full 22ch")
    from src.data.dataset_flood_full import Sen1Floods11FullDataset
    test_flood = Sen1Floods11FullDataset("test")

    ece_flood, probs_f, labels_f = evaluate_ece(
        "outputs/best_segformer_flood_full.pt",
        test_flood, n_samples=300
    )
    print(f"ECE Flood-Full : {ece_flood:.4f}")

    plot_calibration(
        probs_f, labels_f,
        "Flood-Full 22ch",
        "outputs/results/calibration_flood.png"
    )

    # ── 2. ECE sur Landslide-L4S ──────────────────────────
    print("\n2. ECE — Landslide-L4S 22ch")
    test_l4s = L4S22Dataset('test', augment=False)

    ece_l4s, probs_l, labels_l = evaluate_ece(
        "checkpoints/best_segformer_l4s_22ch.pt",
        test_l4s, n_samples=300
    )
    print(f"ECE Landslide-L4S : {ece_l4s:.4f}")

    plot_calibration(
        probs_l, labels_l,
        "Landslide-L4S 22ch",
        "outputs/results/calibration_landslide.png"
    )

    # ── 3. Modality Degradation — Flood ───────────────────
    print("\n3. Modality Degradation — Flood-Full")
    deg_results = modality_degradation_study(
        "outputs/best_segformer_flood_full.pt",
        test_flood
    )

    # ── 4. Résumé final ───────────────────────────────────
    print("\n" + "=" * 60)
    print("RÉSUMÉ ÉVALUATION COMPLÈTE")
    print("=" * 60)
    print(f"ECE Flood-Full      : {ece_flood:.4f}  (0=parfait)")
    print(f"ECE Landslide-L4S   : {ece_l4s:.4f}  (0=parfait)")
    print(f"ΔIoU sans SAR       : {deg_results['full_22ch'] - deg_results['no_sar']:.4f}")
    print(f"ΔIoU sans Optique   : {deg_results['full_22ch'] - deg_results['no_optical']:.4f}")
    print(f"ΔIoU sans Indices   : {deg_results['full_22ch'] - deg_results['no_indices']:.4f}")
    print(f"ΔIoU sans Terrain   : {deg_results['full_22ch'] - deg_results['no_terrain']:.4f}")

    # Sauvegarder
    final = {
        "ece_flood": round(ece_flood, 4),
        "ece_landslide": round(ece_l4s, 4),
        "modality_degradation": {
            k: round(v, 4) for k, v in deg_results.items()
        }
    }
    with open("outputs/results/full_evaluation.json", "w") as f:
        json.dump(final, f, indent=2)
    print("\n✅ Résultats → outputs/results/full_evaluation.json")


if __name__ == "__main__":
    main()