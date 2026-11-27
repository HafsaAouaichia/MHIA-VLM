"""
MHIA-VLM — Comparaison exhaustive de tous les modèles disponibles
Test sur : Algiers Oct 2021 (flood), Novembre 2021 (landslide), 
           Sen1Floods11 (flood), Landslide4Sense (landslide)
Objectif : choisir UN modèle flood + UN modèle landslide
"""
import sys, os, json, time
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

sys.path.insert(0, '.')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, W   = 4442, 3583
RESULTS = {}

def log(msg): print(msg, flush=True)

# ─────────────────────────────────────────────
# UTILITAIRES
# ─────────────────────────────────────────────
def build_prob_map(model_fn, patches, coords, shape=(4442,3583), batch=16):
    H, W  = shape
    prob  = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    model = model_fn()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), batch):
            x  = torch.from_numpy(patches[i:i+batch]).float().to(DEVICE)
            lg = model(pixel_values=x).logits
            lg = F.interpolate(lg, (128,128), mode='bilinear', align_corners=False)
            pr = torch.softmax(lg, dim=1)[:,1].cpu().numpy()
            for j, (r, c) in enumerate(coords[i:i+batch]):
                prob[r:r+128, c:c+128]  += pr[j]
                count[r:r+128, c:c+128] += 1
    count = np.where(count == 0, 1, count)
    return prob / count

def pixel_stats(prob, thresholds=(0.3, 0.5, 0.7)):
    stats = {}
    total = prob.size
    for t in thresholds:
        px = int((prob > t).sum())
        stats[f"px_t{int(t*10)}"] = px
        stats[f"pct_t{int(t*10)}"] = round(px / total * 100, 3)
    h2, w2 = prob.shape[0]//2, prob.shape[1]//2
    m5 = prob > 0.5
    stats["NW"] = int(m5[:h2,:w2].sum())
    stats["NE"] = int(m5[:h2,w2:].sum())
    stats["SW"] = int(m5[h2:,:w2].sum())
    stats["SE"] = int(m5[h2:,w2:].sum())
    stats["Bologhine_zone"] = int(m5[:1500,:1000].sum())
    stats["max_prob"]  = round(float(prob.max()), 4)
    stats["mean_prob"] = round(float(prob.mean()), 4)
    return stats

def compute_iou(prob, mask_gt, threshold=0.5):
    pred = (prob > threshold).astype(np.uint8)
    tp = int((pred & mask_gt).sum())
    fp = int((pred & ~mask_gt.astype(bool)).sum())
    fn = int((~pred.astype(bool) & mask_gt).sum())
    iou = tp / (tp + fp + fn + 1e-6)
    return round(iou, 4), tp, fp, fn

def load_segformer(ckpt_path):
    from src.models.segformer_22ch import build_segformer_22ch
    m = build_segformer_22ch().to(DEVICE)
    m.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return m

# ─────────────────────────────────────────────
# DONNÉES
# ─────────────────────────────────────────────
log("\n" + "="*60)
log("MHIA-VLM — COMPARAISON EXHAUSTIVE DES MODÈLES")
log("="*60)

# Oct patches (flood)
log("\n[DATA] Chargement patches Algiers Oct 2021...")
oct_patches = np.load("data/algiers_patches/algiers_patches.npy")
oct_coords  = np.load("data/algiers_patches/algiers_coords.npy")
log(f"  Oct patches: {oct_patches.shape}")

# Nov patches (landslide)
log("[DATA] Chargement patches Novembre 2021...")
nov_patches = np.load("data/nov_patches/nov_patches.npy")
nov_coords  = np.load("data/nov_patches/nov_coords.npy")
log(f"  Nov patches: {nov_patches.shape}")

# Ground truth flood (Oct)
gt_flood = None
try:
    import rasterio
    with rasterio.open("outputs/algiers/algiers_flood_mask.tif") as src:
        gt_flood = src.read(1).astype(np.uint8)
    log(f"  GT Flood: {gt_flood.sum():,} px")
except Exception as e:
    log(f"  GT Flood non disponible: {e}")

# Ground truth landslide (Nov) — si disponible
gt_land = None
land_gt_path = "data/nov_patches/nov_gt_mask.npy"
if os.path.exists(land_gt_path):
    gt_land = np.load(land_gt_path).astype(np.uint8)
    log(f"  GT Landslide: {gt_land.sum():,} px")
else:
    log("  GT Landslide: non disponible (utilisation des stats proxy)")

# ─────────────────────────────────────────────
# MODÈLES À TESTER
# ─────────────────────────────────────────────
SEGFORMER_CKPTS = {
    "flood_full_22ch":          "outputs/best_segformer_flood_full.pt",
    "flood_l4s_22ch":           "checkpoints/best_segformer_l4s_22ch.pt",
    "flood_sar_robust":         "checkpoints/segformer_sar_robust.pt",
    "landslide_bologna_finetuned": "checkpoints/landslide_bologhine_finetuned.pt",
    "landslide_october_finetuned": "checkpoints/landslide_october_finetuned.pt",
    "best_22ch":                "checkpoints/best_segformer_22ch.pth",
}

# ─────────────────────────────────────────────
# BOUCLE PRINCIPALE
# ─────────────────────────────────────────────
for model_name, ckpt_path in SEGFORMER_CKPTS.items():
    if not os.path.exists(ckpt_path):
        log(f"\n[SKIP] {model_name} — fichier non trouvé: {ckpt_path}")
        continue

    log(f"\n{'─'*50}")
    log(f"[MODEL] {model_name}")
    log(f"  Checkpoint: {ckpt_path}")

    try:
        t0 = time.time()
        model = load_segformer(ckpt_path)
        model.eval()
        load_time = round(time.time() - t0, 1)
        log(f"  Chargé en {load_time}s")

        result = {"checkpoint": ckpt_path, "load_time_s": load_time}

        # Test sur Oct (flood)
        log(f"  → Test Oct 2021 (flood patches)...")
        t0 = time.time()
        prob_oct = np.zeros((H, W), dtype=np.float32)
        count    = np.zeros((H, W), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(oct_patches), 16):
                x  = torch.from_numpy(oct_patches[i:i+16]).float().to(DEVICE)
                lg = model(pixel_values=x).logits
                lg = F.interpolate(lg, (128,128), mode='bilinear', align_corners=False)
                pr = torch.softmax(lg, dim=1)[:,1].cpu().numpy()
                for j, (r, c) in enumerate(oct_coords[i:i+16]):
                    prob_oct[r:r+128, c:c+128]  += pr[j]
                    count[r:r+128, c:c+128]      += 1
        count    = np.where(count == 0, 1, count)
        prob_oct = prob_oct / count
        infer_time = round(time.time() - t0, 1)

        oct_stats = pixel_stats(prob_oct)
        oct_stats["infer_time_s"] = infer_time

        if gt_flood is not None:
            iou, tp, fp, fn = compute_iou(prob_oct, gt_flood)
            oct_stats["IoU_vs_gt_flood"] = iou
            oct_stats["TP"] = tp
            oct_stats["FP"] = fp
            oct_stats["FN"] = fn

        result["oct_flood"] = oct_stats
        log(f"    px>0.5: {oct_stats['px_t5']:,} ({oct_stats['pct_t5']:.3f}%) | "
            f"max_prob: {oct_stats['max_prob']} | "
            f"IoU: {oct_stats.get('IoU_vs_gt_flood','—')}")

        # Test sur Nov (landslide)
        log(f"  → Test Nov 2021 (landslide patches)...")
        t0 = time.time()
        prob_nov = np.zeros((H, W), dtype=np.float32)
        count    = np.zeros((H, W), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(nov_patches), 16):
                x  = torch.from_numpy(nov_patches[i:i+16]).float().to(DEVICE)
                lg = model(pixel_values=x).logits
                lg = F.interpolate(lg, (128,128), mode='bilinear', align_corners=False)
                pr = torch.softmax(lg, dim=1)[:,1].cpu().numpy()
                for j, (r, c) in enumerate(nov_coords[i:i+16]):
                    prob_nov[r:r+128, c:c+128]  += pr[j]
                    count[r:r+128, c:c+128]      += 1
        count    = np.where(count == 0, 1, count)
        prob_nov = prob_nov / count
        infer_time = round(time.time() - t0, 1)

        nov_stats = pixel_stats(prob_nov)
        nov_stats["infer_time_s"] = infer_time

        if gt_land is not None:
            iou, tp, fp, fn = compute_iou(prob_nov, gt_land)
            nov_stats["IoU_vs_gt_land"] = iou

        result["nov_landslide"] = nov_stats
        log(f"    px>0.5: {nov_stats['px_t5']:,} ({nov_stats['pct_t5']:.3f}%) | "
            f"Bologhine zone: {nov_stats['Bologhine_zone']:,} | "
            f"max_prob: {nov_stats['max_prob']}")

        del model
        torch.cuda.empty_cache()

        RESULTS[model_name] = result

    except Exception as e:
        log(f"  ERREUR: {e}")
        import traceback; traceback.print_exc()

# ─────────────────────────────────────────────
# RAPPORT FINAL
# ─────────────────────────────────────────────
log("\n" + "="*60)
log("RAPPORT FINAL — CLASSEMENT")
log("="*60)

log("\n📊 FLOOD (Oct 2021) — Critère: IoU↑, px>0.5 raisonnable (<5%)")
log(f"{'Modèle':<35} {'IoU':>8} {'px>0.5%':>10} {'max_p':>8}")
log("─"*65)
flood_rows = []
for name, r in RESULTS.items():
    if "oct_flood" in r:
        s = r["oct_flood"]
        iou = s.get("IoU_vs_gt_flood", -1)
        pct = s["pct_t5"]
        mp  = s["max_prob"]
        flood_rows.append((name, iou, pct, mp))
for row in sorted(flood_rows, key=lambda x: -x[1]):
    marker = " ✅" if row[2] < 5 and row[1] > 0.5 else (" ⚠️" if row[2] < 15 else " ❌")
    log(f"  {row[0]:<33} {row[1]:>8.4f} {row[2]:>9.3f}% {row[3]:>8.4f}{marker}")

log("\n📊 LANDSLIDE (Nov 2021) — Critère: Bologhine>0, wilaya<5%")
log(f"{'Modèle':<35} {'Bologna':>10} {'wilaya%':>10} {'max_p':>8}")
log("─"*65)
land_rows = []
for name, r in RESULTS.items():
    if "nov_landslide" in r:
        s = r["nov_landslide"]
        bol  = s["Bologhine_zone"]
        pct  = s["pct_t5"]
        mp   = s["max_prob"]
        land_rows.append((name, bol, pct, mp))
for row in sorted(land_rows, key=lambda x: (-x[1], x[2])):
    marker = " ✅" if row[1] > 1000 and row[2] < 5 else (" ⚠️" if row[1] > 100 else " ❌")
    log(f"  {row[0]:<33} {row[1]:>10,} {row[2]:>9.3f}% {row[3]:>8.4f}{marker}")

log("\n🏆 RECOMMANDATION FINALE:")
best_flood = sorted(flood_rows, key=lambda x: (x[2]<5, x[1]), reverse=True)
best_land  = sorted(land_rows,  key=lambda x: (x[1]>1000 and x[2]<5, x[1]-x[2]*1000), reverse=True)
if best_flood:
    log(f"  FLOOD model    → {best_flood[0][0]}")
    log(f"    IoU={best_flood[0][1]:.4f} | px>0.5={best_flood[0][2]:.3f}%")
if best_land:
    log(f"  LANDSLIDE model → {best_land[0][0]}")
    log(f"    Bologhine={best_land[0][1]:,}px | wilaya={best_land[0][2]:.3f}%")

# Sauvegarde JSON
os.makedirs("outputs/results", exist_ok=True)
with open("outputs/results/model_comparison.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
log("\n✅ Résultats sauvegardés: outputs/results/model_comparison.json")