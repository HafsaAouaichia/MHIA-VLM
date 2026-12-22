"""
Evalue au protocole standard (tuiles entieres, pixels -1 ignores) les checkpoints de train_flood_sar_factor.py, en mode SAR seul.
Usage (racine du projet) :  python experiments\eval_sar_factor_standard.py lr10 0 1 2
        (premier argument = tag ; ensuite les graines ; ajouter --two pour le tag vv_vh)
Sortie : outputs/results/sar_factor_<tag>_standard.json
"""
import sys, os, json
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
sys.argv_ = sys.argv[1:]
two = "--two" in sys.argv_; args = [a for a in sys.argv_ if a != "--two"]
tag, seeds = args[0], [int(s) for s in args[1:]]
from src.data.dataset_flood_full import HAND, build_stack
import importlib.util
spec = importlib.util.spec_from_file_location("efs", "experiments/eval_flood_standard.py")
src = open("experiments/eval_flood_standard.py", encoding="utf-8").read().split("res = {}")[0]
ns = {}; exec(compile(src, "efs_head", "exec"), ns)
stems, raw_label, sc, add, load_model = ns["stems"], ns["raw_label"], ns["sc"], ns["add"], ns["load_model"]
ZERO = list(range(3, 20)) + ([2] if two else [])
res = {}
for split in ("test", "bolivia"):
    stacks = [(build_stack(f"{HAND}/S1Hand/{st}_S1Hand.tif", f"{HAND}/S2Hand/{st}_S2Hand.tif"), raw_label(st)) for st in stems(split)]
    for s in seeds:
        m = load_model(f"outputs/best_segformer_flood_sar_factor_{tag}_s{s}.pt"); c = [0, 0, 0]
        with torch.no_grad():
            for x, raw in stacks:
                t = torch.from_numpy(x)[None].cuda()
                for ch in ZERO: t[:, ch] = 0
                lg = F.interpolate(m(pixel_values=t).logits, size=raw.shape, mode="bilinear", align_corners=False)
                add(c, lg.argmax(1)[0].cpu().numpy() == 1, raw)
        res[f"{split} | {tag} s{s}"] = sc(c); print(split, tag, s, res[f"{split} | {tag} s{s}"]); del m; torch.cuda.empty_cache()
    if len(seeds) > 1:
        rows = [res[f"{split} | {tag} s{s}"] for s in seeds]
        res[f"{split} | {tag} | moyenne"] = {k: dict(mean=round(float(np.mean([r[k] for r in rows])), 4),
            std=round(float(np.std([r[k] for r in rows], ddof=1)), 4)) for k in ("iou", "f1", "precision", "recall")}
        print(split, "moyenne", res[f"{split} | {tag} | moyenne"])
os.makedirs("outputs/results", exist_ok=True)
json.dump(res, open(f"outputs/results/sar_factor_{tag}_standard.json", "w"), indent=2)
