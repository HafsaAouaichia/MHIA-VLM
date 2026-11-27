"""
Fonctions d'inférence SegFormer + statistiques.
"""
import numpy as np
import torch
import torch.nn.functional as F
import streamlit as st

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── SEUILS OPTIMISÉS ──────────────────────────────────────────────
# Flood : 0.5 (standard)
# Landslide : 0.35 (ajusté pour le modèle V2, IoU test = 0.4875)
THR_FLOOD = 0.5
THR_LANDSLIDE = 0.35  # ← AJOUTER CETTE LIGNE


def infer(model, patches, coords, shape=(4442, 3583), batch=32, thr=0.5):
    """
    Inférence avec barre de progression Streamlit
    """
    H, W = shape
    prob = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    bar = st.progress(0)

    with torch.no_grad():
        for i in range(0, len(patches), batch):
            x = torch.from_numpy(patches[i:i + batch]).float().to(DEVICE)
            lg = model(pixel_values=x).logits
            lg = F.interpolate(lg, (128, 128), mode="bilinear", align_corners=False)
            pr = torch.softmax(lg, dim=1)[:, 1].cpu().numpy()

            for j, (r, col) in enumerate(coords[i:i + batch]):
                h = min(128, H - r)
                w = min(128, W - col)
                prob[r:r + h, col:col + w] += pr[j][:h, :w]
                cnt[r:r + h, col:col + w] += 1

            bar.progress(min(1.0, (i + batch) / len(patches)))

    cnt = np.where(cnt == 0, 1, cnt)
    prob = prob / cnt
    return prob, (prob > thr).astype(np.uint8)


def get_flood_stats(mask, prob):
    """Statistiques flood"""
    H, W = mask.shape
    h2, w2 = H // 2, W // 2
    zs = {
        "nord_ouest_cote": float(mask[:h2, :w2].mean() * 100),
        "nord_est_cote": float(mask[:h2, w2:].mean() * 100),
        "sud_ouest_tell_atlas": float(mask[h2:, :w2].mean() * 100),
        "sud_est_tell_atlas": float(mask[h2:, w2:].mean() * 100),
    }
    return {
        "flooded_pixels": int(mask.sum()),
        "flood_percentage": float(mask.mean() * 100),
        "max_probability": float(prob.max()),
        "zone_stats": zs,
        "most_affected_zone": max(zs, key=zs.get),
        "affected_area_km2": round(int(mask.sum()) * 0.0001, 2),
    }


def get_ls_stats(mask, prob):
    """Statistiques landslide"""
    if mask is None:
        return {
            "landslide_pixels": 0,
            "landslide_percentage": 0.0,
            "max_probability": 0.0,
        }
    return {
        "landslide_pixels": int(mask.sum()),
        "landslide_percentage": float(mask.mean() * 100),
        "max_probability": float(prob.max()) if prob is not None else 0.0,
    }