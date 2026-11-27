"""Table 5 : dependance du modele flood sans dropout a chaque groupe de canaux (mis a zero a l'inference).
Disposition flood : 0-2 SAR | 3-15 bandes Sentinel-2 | 16-19 NDVI,NDWI,MNDWI,EVI | 20-21 vides.
Lancer depuis la racine :  python eval_ablation_groups.py [checkpoint]
"""
import sys, json
sys.path.insert(0, ".")
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "outputs/best_segformer_flood_full.pt"
SETS = {
    "aucun (modele complet)": [],
    "aucun (2e passage, determinisme)": [],
    "SAR (0-2)": [0, 1, 2],
    "bandes optiques (3-15)": list(range(3, 16)),
    "indices spectraux (16-19)": [16, 17, 18, 19],
    "NDWI + MNDWI (17-18)": [17, 18],
    "MNDWI + EVI (18-19)": [18, 19],
    "canaux vides (20-21)": [20, 21],
}
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
model = build_segformer_22ch().cuda(); model.load_state_dict(state); model.eval()
loader = DataLoader(Sen1Floods11FullDataset("test"), batch_size=4, shuffle=False, num_workers=0)
res = {}
for name, chans in SETS.items():
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            for c in chans: x[:, c] = 0.0
            lg = F.interpolate(model(pixel_values=x).logits, size=(512, 512), mode="bilinear", align_corners=False)
            p = lg.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    iou = tp / (tp + fp + fn + 1e-9)
    res[name] = {"iou": round(iou, 4), "tp": tp, "fp": fp, "fn": fn}
    print(f"{name:40s} IoU {iou:.4f}")
json.dump({"checkpoint": CKPT, "results": res}, open("outputs/ablation_groups_remeasured.json", "w"), indent=2)
print("-> outputs/ablation_groups_remeasured.json")
