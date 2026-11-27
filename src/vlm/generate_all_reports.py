import sys, os, json, torch
import numpy as np
import torch.nn.functional as F
import rasterio
from transformers import pipeline
sys.path.insert(0, '.')
from src.data.dataset_flood_full import build_stack
from src.models.segformer_22ch import build_segformer_22ch

BASE = "data/sen1floods11/sen1floods11/v1.1"
HAND = f"{BASE}/data/flood_events/HandLabeled"

# ── Charger SegFormer ─────────────────────────────────────
model = build_segformer_22ch()
model.load_state_dict(torch.load("outputs/best_segformer_flood_full.pt", map_location="cpu"))
model.eval()

# ── Charger Qwen (déjà en cache) ─────────────────────────
print("Chargement Qwen2.5...")
pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    dtype=torch.float32,
    device_map="auto",
)

# ── 5 samples variés du test set ─────────────────────────
import pandas as pd
df = pd.read_csv(f"{BASE}/splits/flood_handlabeled/flood_test_data.csv", header=None)

samples_info = []
for row in df.itertuples(index=False):
    stem = os.path.basename(str(row[0]).strip()).replace("_S1Hand.tif","")
    s1 = f"{HAND}/S1Hand/{stem}_S1Hand.tif"
    s2 = f"{HAND}/S2Hand/{stem}_S2Hand.tif"
    lb = f"{HAND}/LabelHand/{stem}_LabelHand.tif"
    if all(os.path.exists(p) for p in [s1,s2,lb]):
        with rasterio.open(lb) as src:
            lbl = src.read(1)
            pct = float((lbl==1).mean()*100)
        samples_info.append((stem, pct, s1, s2, lb))

# Trier par % flood et prendre 5 variés
samples_info.sort(key=lambda x: x[1])
# Prendre: très faible, faible, moyen, fort, très fort
indices = [0, len(samples_info)//4, len(samples_info)//2,
           3*len(samples_info)//4, len(samples_info)-1]
selected = [samples_info[i] for i in indices]

print(f"\n5 samples sélectionnés :")
for s in selected:
    print(f"  {s[0]:<35} flood={s[1]:.1f}%")

# ── Générer un rapport par sample ────────────────────────
os.makedirs("outputs/reports", exist_ok=True)
all_reports = []

for stem, flood_gt_pct, s1_path, s2_path, lbl_path in selected:
    print(f"\nTraitement : {stem}")
    country = stem.split("_")[0]

    # Prédiction
    stack = build_stack(s1_path, s2_path)
    img_tensor = torch.from_numpy(stack).unsqueeze(0)
    with torch.no_grad():
        logits = model(pixel_values=img_tensor).logits
        logits_up = F.interpolate(logits, size=(512,512),
                                   mode='bilinear', align_corners=False)
        pred = logits_up.argmax(dim=1).squeeze().numpy()

    with rasterio.open(lbl_path) as src:
        gt = src.read(1)
        gt = np.where(gt==-1, 0, gt)

    flood_pct = float((pred==1).mean()*100)
    tp = ((pred==1)&(gt==1)).sum()
    fp = ((pred==1)&(gt==0)).sum()
    fn = ((pred==0)&(gt==1)).sum()
    iou = float(tp/(tp+fp+fn+1e-6))

    # Déterminer sévérité
    if flood_pct < 10:
        severity = "low"
    elif flood_pct < 30:
        severity = "moderate"
    elif flood_pct < 60:
        severity = "high"
    else:
        severity = "critical"

    # Prompt
    prompt = f"""You are an expert in post-disaster remote sensing analysis.

POST-EVENT ANALYSIS CONTEXT:
- Event location: {country}
- Hazard type: Flood
- Modality: Sentinel-1 SAR (VV+VH) + Sentinel-2 optical (22 channels)
- Predicted flooded area: {flood_pct:.1f}% of scene
- Model IoU confidence: {iou:.3f}
- Severity assessment: {severity}

Generate a JSON situation report:
{{
  "hazard_type": "flood",
  "confidence": {round(iou,3)},
  "severity": "{severity}",
  "affected_area_pct": {round(flood_pct,1)},
  "evidence": ["evidence from SAR", "evidence from optical", "terrain context"],
  "recommended_actions": ["action 1", "action 2", "action 3"],
  "uncertainty_flags": ["uncertainty 1", "uncertainty 2"],
  "priority_score": 0 to 10
}}

Respond with valid JSON only."""

    messages = [
        {"role": "system", "content": "You are a disaster response expert. Respond with valid JSON only."},
        {"role": "user", "content": prompt}
    ]

    output   = pipe(messages, max_new_tokens=400)
    response = output[0]["generated_text"][-1]["content"]

    # Parser JSON
    try:
        start  = response.find("{")
        end    = response.rfind("}") + 1
        report = json.loads(response[start:end])
    except:
        report = {"hazard_type": "flood", "confidence": iou,
                  "severity": severity, "affected_area_pct": flood_pct,
                  "raw_response": response}

    report["sample_id"]  = stem
    report["country"]    = country
    report["flood_pct"]  = round(flood_pct, 1)
    report["gt_iou"]     = round(iou, 3)
    report["modality"]   = "SAR+Optical 22ch"

    # Sauvegarder
    out_path = f"outputs/reports/sitrep_{stem}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✅ IoU={iou:.3f}  flood={flood_pct:.1f}%  severity={severity}")
    print(f"     Sauvegardé : {out_path}")
    all_reports.append(report)

# ── Résumé final ─────────────────────────────────────────
print("\n" + "="*55)
print("   RÉSUMÉ — 5 SITREPS GÉNÉRÉS")
print("="*55)
print(f"{'Sample':<30} {'Flood%':>7} {'IoU':>6} {'Severity':>10}")
print("-"*55)
for r in all_reports:
    print(f"{r['sample_id'][:30]:<30} {r['flood_pct']:>7.1f} "
          f"{r['gt_iou']:>6.3f} {r.get('severity','?'):>10}")

# Sauvegarder le résumé
with open("outputs/reports/all_sitreps_summary.json", "w") as f:
    json.dump(all_reports, f, indent=2)
print("\n✅ Résumé sauvegardé : outputs/reports/all_sitreps_summary.json")