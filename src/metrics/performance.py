"""
performance.py
Métriques de performance pour l'évaluation des modèles
Aligné avec le project summary § "Evaluate performance on established benchmarks"
"""
import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.metrics import confusion_matrix, roc_curve, auc


def compute_detection_metrics(
    mask: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    prob: Optional[np.ndarray] = None,
) -> Dict:
    """
    Calcule les métriques de détection.
    
    Args:
        mask: Masque binaire prédit (H, W)
        ground_truth: Masque binaire de référence (H, W)
        prob: Carte de probabilité (H, W)
    
    Returns:
        Dictionnaire des métriques
    """
    metrics = {
        "pixels_detected": int(mask.sum()),
        "detection_ratio": float(mask.sum() / (mask.shape[0] * mask.shape[1]) * 100),
    }
    
    if ground_truth is not None:
        # Matrice de confusion
        cm = confusion_matrix(
            ground_truth.ravel(),
            mask.ravel(),
            labels=[0, 1]
        )
        
        tn, fp, fn, tp = cm.ravel()
        
        # Métriques de base
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        iou = tp / (tp + fp + fn + 1e-6)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)
        
        metrics.update({
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "iou": float(iou),
            "accuracy": float(accuracy),
        })
    
    if prob is not None:
        # Statistiques de probabilité
        metrics.update({
            "prob_mean": float(prob.mean()),
            "prob_std": float(prob.std()),
            "prob_max": float(prob.max()),
            "prob_p90": float(np.percentile(prob, 90)),
            "prob_p99": float(np.percentile(prob, 99)),
        })
    
    return metrics


def compute_iou_per_zone(
    mask: np.ndarray,
    ground_truth: np.ndarray,
    min_pixels: int = 50
) -> Dict:
    """
    Calcule l'IoU par zone (composante connexe).
    
    Args:
        mask: Masque binaire prédit
        ground_truth: Masque binaire de référence
        min_pixels: Taille minimale des composantes à considérer
    
    Returns:
        Dictionnaire avec IoU par zone et global
    """
    from scipy import ndimage
    
    # Composantes connexes dans le masque prédit
    labels, n_labels = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    
    zone_ious = []
    
    for i in range(1, n_labels + 1):
        if sizes[i] < min_pixels:
            continue
        
        zone_mask = (labels == i)
        tp = np.sum(zone_mask & ground_truth)
        fp = np.sum(zone_mask & ~ground_truth)
        fn = np.sum(~zone_mask & ground_truth)
        
        iou = tp / (tp + fp + fn + 1e-6)
        zone_ious.append({
            "zone_id": i,
            "pixels": int(sizes[i]),
            "iou": float(iou),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        })
    
    # IoU global pondéré par la taille des zones
    if zone_ious:
        total_pixels = sum(z["pixels"] for z in zone_ious)
        weighted_iou = sum(z["iou"] * z["pixels"] for z in zone_ious) / total_pixels
    else:
        weighted_iou = 0.0
    
    return {
        "zones": zone_ious,
        "n_zones": len(zone_ious),
        "weighted_iou": float(weighted_iou),
        "mean_iou": float(np.mean([z["iou"] for z in zone_ious])) if zone_ious else 0.0,
    }


def compute_roc_metrics(prob: np.ndarray, ground_truth: np.ndarray) -> Dict:
    """
    Calcule les métriques ROC (AUC, courbe).
    
    Args:
        prob: Carte de probabilité (H, W)
        ground_truth: Masque binaire de référence (H, W)
    
    Returns:
        Dictionnaire avec AUC et points de la courbe ROC
    """
    # S'amuser à 1000 points pour le calcul
    sample_size = min(10000, prob.size)
    idx = np.random.choice(prob.size, sample_size, replace=False)
    
    y_true = ground_truth.ravel()[idx]
    y_score = prob.ravel()[idx]
    
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    return {
        "auc": float(roc_auc),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }


def compute_all_metrics(
    mask: np.ndarray,
    prob: Optional[np.ndarray] = None,
    ground_truth: Optional[np.ndarray] = None,
) -> Dict:
    """
    Calcule toutes les métriques disponibles.
    """
    metrics = compute_detection_metrics(mask, ground_truth, prob)
    
    if ground_truth is not None:
        # IoU par zone
        zone_iou = compute_iou_per_zone(mask, ground_truth)
        metrics.update({
            "zone_iou_weighted": zone_iou["weighted_iou"],
            "zone_iou_mean": zone_iou["mean_iou"],
            "n_zones": zone_iou["n_zones"],
        })
        
        # ROC
        if prob is not None:
            roc = compute_roc_metrics(prob, ground_truth)
            metrics["auc"] = roc["auc"]
    
    return metrics


def format_metrics_for_report(metrics: Dict) -> str:
    """
    Formate les métriques pour un rapport lisible.
    """
    lines = []
    
    if "iou" in metrics:
        lines.append(f"IoU: {metrics['iou']:.4f}")
    if "f1" in metrics:
        lines.append(f"F1: {metrics['f1']:.4f}")
    if "precision" in metrics:
        lines.append(f"Precision: {metrics['precision']:.4f}")
    if "recall" in metrics:
        lines.append(f"Recall: {metrics['recall']:.4f}")
    if "auc" in metrics:
        lines.append(f"AUC: {metrics['auc']:.4f}")
    if "detection_ratio" in metrics:
        lines.append(f"Detection ratio: {metrics['detection_ratio']:.2f}%")
    
    return "\n".join(lines)