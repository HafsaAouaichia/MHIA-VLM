"""
Evalue au protocole standard (tuiles entieres, pixels -1 ignores) les modeles a dropout entraines avec les taux x10.
Usage (racine du projet) :  python experiments\\eval_dropout_lr10_standard.py 0 1 2
Sortie : outputs/results/dropout_lr10_standard.json
"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
from src.data.dataset_flood_full import HAND, build_stack
src = open("experiments/eval_flood_standard.py", encoding="utf-8").read().split("res = {}")[0]
ns = {}; exec(compile(src, "efs_head", "exec"), ns)
stems, raw_label, sc, add, load_model = ns["stems"], ns["raw_label"], ns["sc"], ns["add"], ns["load_model"]
seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
MODES = (("entree complete", []), ("canaux 3-19 a zero", list(range(3, 20))))
res = {}
for split in ("test", "bolivia"):
    stacks = [(build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif"), raw_label(st)) for st in stems(split)]
    for s in seeds:
        m = load_model(f"outputs/best_segformer_flood_dropout_lr10_s{s}.pt")
        for mode, zero in MODES:
            c = [0, 0, 0]
            with torch.no_grad():
                for x, raw in stacks:
                    t = torch.from_numpy(x)[None].cuda()
                    for ch in zero: t[:, ch] = 0
                    lg = F.interpolate(m(pixel_values=t).logits, size=raw.shape, mode="bilinear", align_corners=False)
                    add(c, lg.argmax(1)[0].cpu().numpy() == 1, raw)
            res[f"{split} | dropout lr10 s{s} | {mode}"] = sc(c); print(split, s, mode, res[f"{split} | dropout lr10 s{s} | {mode}"])
        del m; torch.cuda.empty_cache()
    if len(seeds) > 1:
        for mode, _ in MODES:
            rows = [res[f"{split} | dropout lr10 s{s} | {mode}"] for s in seeds]
            res[f"{split} | dropout lr10 | {mode} | moyenne"] = {k: dict(mean=round(float(np.mean([r[k] for r in rows])), 4),
                std=round(float(np.std([r[k] for r in rows], ddof=1)), 4)) for k in ("iou", "f1", "precision", "recall")}
            print(split, mode, "moyenne", res[f"{split} | dropout lr10 | {mode} | moyenne"])
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open("outputs/results/dropout_lr10_standard.json", "w"), indent=2)
