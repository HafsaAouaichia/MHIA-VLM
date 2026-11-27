"""
Évalue le détecteur flood déployé avec plusieurs ensembles de canaux mis à zéro.

Disposition du flood (dataset_flood_full.py) :
  0-2 VV, VH, VV-VH | 3-15 les 13 bandes Sentinel-2 | 16-19 NDVI, NDWI, MNDWI, EVI | 20-21 vides

  - masque d'origine (celui du dropout et de test_only.py) : canaux 5-17  -> laisse B1, B2, MNDWI, EVI
  - masque complet des canaux dérivés de l'optique       : canaux 3-19  -> SAR seul (VV, VH, ratio)

Lancer depuis la racine du projet :   python scripts/eval_flood_masking.py
Sorties : outputs/flood_masking_eval.json et .txt
"""
import sys, os, json
sys.path.insert(0, ".")
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "outputs/best_segformer_flood_dropout.pt"
SETS = {
    "aucun masque (entrée complète)": [],
    "canaux 5-17 (masque d'origine)": list(range(5, 18)),
    "canaux 3-19 (tout l'optique et ses indices : SAR seul)": list(range(3, 20)),
    "canaux 5-19 (origine + MNDWI + EVI, B1 et B2 restent)": list(range(5, 20)),
    "canaux 3-4 seulement (B1, B2)": [3, 4],
    "canaux 18-19 seulement (MNDWI, EVI)": [18, 19],
}
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = build_segformer_22ch().cuda(); model.load_state_dict(ck["model_state_dict"]); model.eval()
loader = DataLoader(Sen1Floods11FullDataset("test"), batch_size=4, shuffle=False, num_workers=0)
res, lines = {}, []
for name, chans in SETS.items():
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            for c in chans: x[:, c] = 0.0
            lg = F.interpolate(model(pixel_values=x).logits, size=(512, 512), mode="bilinear", align_corners=False)
            p = lg.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    iou = tp / (tp + fp + fn + 1e-9); f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
    res[name] = {"iou": round(iou, 4), "f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)}
    lines.append(f"{name:62s} IoU {iou:.4f}  F1 {f1:.4f}  P {prec:.4f}  R {rec:.4f}")
    print(lines[-1])
os.makedirs("outputs", exist_ok=True)
json.dump({"checkpoint": CKPT, "results": res}, open("outputs/flood_masking_eval.json", "w"), indent=2)
open("outputs/flood_masking_eval.txt", "w", encoding="utf-8").write("\n".join(lines))
print("-> outputs/flood_masking_eval.json / .txt")
