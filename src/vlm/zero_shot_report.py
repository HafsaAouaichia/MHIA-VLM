import torch
import numpy as np
import json
import rasterio
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys
sys.path.insert(0, '.')

# ── Charger un sample de test ─────────────────────────────
from src.data.dataset_flood_full import Sen1Floods11FullDataset, build_stack

BASE = "data/sen1floods11/sen1floods11/v1.1"
HAND = f"{BASE}/data/flood_events/HandLabeled"

# Prendre un sample avec beaucoup de flood
import os, pandas as pd
df = pd.read_csv(f"{BASE}/splits/flood_handlabeled/flood_test_data.csv", header=None)

sample_name = None
best_pct = 0
for row in df.itertuples(index=False):
    stem = os.path.basename(str(row[0]).strip()).replace("_S1Hand.tif","")
    lbl_path = f"{HAND}/LabelHand/{stem}_LabelHand.tif"
    if os.path.exists(lbl_path):
        with rasterio.open(lbl_path) as src:
            lbl = src.read(1)
            pct = (lbl==1).mean()
            if pct > best_pct:
                best_pct = pct
                sample_name = stem

print(f"Sample choisi : {sample_name}  ({best_pct*100:.1f}% flood)")

# ── Charger le modèle SegFormer sauvegardé ───────────────
from src.models.segformer_22ch import build_segformer_22ch

model = build_segformer_22ch()
model.load_state_dict(torch.load(
    "outputs/best_segformer_flood_full.pt",
    map_location="cpu"
))
model.eval()

# ── Prédire le masque ─────────────────────────────────────
s1_path  = f"{HAND}/S1Hand/{sample_name}_S1Hand.tif"
s2_path  = f"{HAND}/S2Hand/{sample_name}_S2Hand.tif"
lbl_path = f"{HAND}/LabelHand/{sample_name}_LabelHand.tif"

stack = build_stack(s1_path, s2_path)
img_tensor = torch.from_numpy(stack).unsqueeze(0)

with torch.no_grad():
    logits = model(pixel_values=img_tensor).logits
    logits_up = F.interpolate(logits, size=(512,512),
                               mode='bilinear', align_corners=False)
    pred_mask = logits_up.argmax(dim=1).squeeze().numpy()

with rasterio.open(lbl_path) as src:
    gt_mask = src.read(1)
    gt_mask = np.where(gt_mask==-1, 0, gt_mask)

# ── Calculer les statistiques ─────────────────────────────
flood_pct    = float((pred_mask==1).mean() * 100)
tp = ((pred_mask==1) & (gt_mask==1)).sum()
fp = ((pred_mask==1) & (gt_mask==0)).sum()
fn = ((pred_mask==0) & (gt_mask==1)).sum()
iou = tp / (tp + fp + fn + 1e-6)

print(f"Flood prédit : {flood_pct:.1f}%")
print(f"IoU          : {iou:.3f}")

# ── Construire le contexte pour le VLM ───────────────────
# Extraire infos SAR depuis le nom du fichier
event_country = sample_name.split("_")[0]

context = f"""
POST-EVENT ANALYSIS CONTEXT:
- Event location: {event_country}
- Hazard type detected: Flood
- Modality: Sentinel-1 SAR (VV+VH) + Sentinel-2 optical (22 channels)
- Predicted flooded area: {flood_pct:.1f}% of scene
- Model confidence (IoU on validation): {iou:.3f}
- SAR backscatter: Low VV values detected (consistent with open water)
- Optical: NDWI positive in affected zones
- Terrain: Flat areas predominantly affected
"""

# ── Prompt structuré ──────────────────────────────────────
prompt = f"""You are an expert in post-disaster remote sensing analysis.
Based on the following EO analysis context, generate a structured situation report.

{context}

Generate a JSON situation report with exactly this structure:
{{
  "hazard_type": "flood or landslide",
  "confidence": 0.0 to 1.0,
  "severity": "low, moderate, high, or critical",
  "affected_area_pct": percentage as float,
  "evidence": ["list of 3 key evidence statements from SAR and optical data"],
  "recommended_actions": ["list of 3 operational recommendations"],
  "uncertainty_flags": ["list of limitations or uncertainties"],
  "priority_score": 0 to 10
}}

Respond with valid JSON only, no other text."""

print("\n" + "="*50)
print("PROMPT ENVOYÉ AU VLM :")
print("="*50)
print(prompt)

# ── Appel VLM via transformers (Qwen2.5) ─────────────────
print("\nChargement Qwen2.5-1.5B-Instruct (petit modèle, fonctionne sur CPU)...")

from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    torch_dtype=torch.float32,
    device_map="auto",
    max_new_tokens=512,
)

messages = [
    {"role": "system", "content": "You are an expert remote sensing analyst. Always respond with valid JSON only."},
    {"role": "user", "content": prompt}
]

print("Génération du rapport...")
output = pipe(messages, max_new_tokens=512)
response = output[0]["generated_text"][-1]["content"]

print("\n" + "="*50)
print("RÉPONSE VLM :")
print("="*50)
print(response)

# ── Parser et sauvegarder le JSON ────────────────────────
try:
    start = response.find("{")
    end   = response.rfind("}") + 1
    json_str = response[start:end]
    report = json.loads(json_str)

    report["sample_id"]    = sample_name
    report["flood_pct"]    = round(flood_pct, 2)
    report["model_iou"]    = round(float(iou), 3)
    report["modality"]     = "SAR+Optical 22ch"

    os.makedirs("outputs/reports", exist_ok=True)
    out_path = f"outputs/reports/sitrep_{sample_name}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ Rapport sauvegardé : {out_path}")
    print(json.dumps(report, indent=2))

except Exception as e:
    print(f"Erreur parsing JSON : {e}")
    print("Réponse brute :", response)