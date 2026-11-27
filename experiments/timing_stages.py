"""Temps par etape, scene de Sidi Yahia (patches v3), RTX 3060 portable, fp32. Depuis la racine :
python timing_stages.py
- detecteur landslide : vrais patches (3672), batch 8, comme run_cases_v3.py
- detecteur flood : tuiles 512x512 aleatoires (le temps de calcul ne depend pas du contenu), batch 1, puis extrapole a la scene
- agregation + filtrage composantes : sur les probabilites du detecteur landslide
Les temps sont medianes de 3 passes apres 1 passe d'echauffement. Sortie : outputs/results/timing_stages.json"""
import sys, os, json, time, math
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F
from run_cases_v3 import aggregate, stats, run, UNSEEN, P, THR
from src.models.segformer_22ch import build_segformer_22ch

dev = torch.device("cuda"); sync = torch.cuda.synchronize
def timed(fn, n=3):
    fn(); ts = []                       # echauffement
    for _ in range(n):
        sync(); t = time.perf_counter(); r = fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), r

patches = np.load("data/sidiyahia_patches/sidiyahia_patches.npy", mmap_mode="r"); coords = np.load("data/sidiyahia_patches/sidiyahia_coords.npy")
H, W = 4442, 3583
if os.path.exists("data/sidiyahia_patches/sidiyahia_shape.json"):
    d = json.load(open("data/sidiyahia_patches/sidiyahia_shape.json")); H, W = int(d["H"]), int(d["W"])
print("scene", H, "x", W, "|", len(coords), "patches |", torch.cuda.get_device_name(0))
res = dict(gpu=torch.cuda.get_device_name(0), scene_px=[H, W], n_patches=int(len(coords)))

t_load, arr = timed(lambda: np.array(patches[:512]), 1); res["load_512_patches_s"] = round(t_load, 3)

m = build_segformer_22ch().to(dev).eval()
ck = torch.load("outputs/best_segformer_landslide_v3_adainit.pt", map_location="cpu", weights_only=False)
m.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
t_ls, prob_p = timed(lambda: run(m, patches, coords, True, dev), 3)
res["landslide_detector_s"] = round(t_ls, 1); res["landslide_ms_per_patch"] = round(1000 * t_ls / len(coords), 1)
print("detecteur landslide :", res["landslide_detector_s"], "s", res["landslide_ms_per_patch"], "ms/patch")

t_agg, prob = timed(lambda: aggregate(prob_p, coords, H, W), 3); res["aggregation_s"] = round(t_agg, 2)
t_cc, _ = timed(lambda: [stats(prob, THR, s) for s in (50, 100, 200)], 3); res["components_filter_3_sizes_s"] = round(t_cc, 2)
print("agregation", res["aggregation_s"], "s | composantes (3 tailles)", res["components_filter_3_sizes_s"], "s")

del m; torch.cuda.empty_cache()
mf = build_segformer_22ch().to(dev).eval(); x = torch.randn(1, 22, 512, 512, device=dev)
def fwd():
    with torch.no_grad(): return F.interpolate(mf(pixel_values=x).logits, size=(512, 512), mode="bilinear", align_corners=False)
t_f, _ = timed(fwd, 10)
n_tiles = math.ceil(H / 512) * math.ceil(W / 512)
res["flood_s_per_512_tile"] = round(t_f, 3); res["flood_tiles_nonoverlap"] = n_tiles; res["flood_scene_s_est_nonoverlap"] = round(t_f * n_tiles, 1)
print("flood : %.3f s / tuile 512 | %d tuiles sans recouvrement -> ~%.1f s" % (t_f, n_tiles, t_f * n_tiles))
res["peak_gpu_mem_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
os.makedirs("outputs/results", exist_ok=True); json.dump(res, open("outputs/results/timing_stages.json", "w"), indent=2); print(json.dumps(res, indent=2))
