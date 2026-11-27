import sys, os, json
sys.path.insert(0, ".")
import numpy as np
from scipy import ndimage

CKPT = "outputs/best_segformer_landslide_v3_adainit.pt"
THR = 0.35
SIZES = (50, 100, 200)
UNSEEN = [0, 1, 2, 3, 4, 15, 16, 17, 20, 21]
CASES = {
    "Souk Ahras": ("data/soukahras_patches/soukahras_patches.npy", "data/soukahras_patches/soukahras_coords.npy", "data/soukahras_patches/soukahras_shape.json"),
    "Sidi Yahia": ("data/sidiyahia_patches/sidiyahia_patches.npy", "data/sidiyahia_patches/sidiyahia_coords.npy", "data/sidiyahia_patches/sidiyahia_shape.json"),
    "Bologhine (land_bolivhine)": ("data/land_bolivhine_patches/land_bolivhine_patches.npy", "data/land_bolivhine_patches/land_bolivhine_coords.npy", None),
    "Bologhine (bolivhine)": ("data/bolivhine_patches/bolivhine_patches.npy", "data/bolivhine_patches/bolivhine_coords.npy", None),
}
P = 128

def scene_shape(coords, shape_json):
    if shape_json and os.path.exists(shape_json):
        d = json.load(open(shape_json)); return int(d["H"]), int(d["W"])
    return int(coords[:, 0].max()) + P, int(coords[:, 1].max()) + P

def aggregate(probs, coords, H, W):
    s = np.zeros((H, W), np.float32); n = np.zeros((H, W), np.float32)
    for p, (r, c) in zip(probs, coords):
        s[r:r + P, c:c + P] += p; n[r:r + P, c:c + P] += 1
    return s / np.maximum(n, 1)

def stats(prob, thr, min_size):
    m = prob > thr
    lab, _ = ndimage.label(m)
    sizes = np.bincount(lab.ravel())
    small = sizes < min_size; small[0] = False
    m = m & ~small[lab]
    return int(m.sum()), (float(prob[m].max()) if m.any() else 0.0)

def run(model, patches, coords, zero_unseen, device):
    import torch, torch.nn.functional as F
    out = []
    with torch.no_grad():
        for i in range(0, len(coords), 8):
            x = torch.from_numpy(np.array(patches[i:i + 8])).float().to(device)
            if zero_unseen:
                x[:, UNSEEN] = 0
            lg = F.interpolate(model(pixel_values=x).logits, size=(P, P), mode="bilinear", align_corners=False)
            out.append(lg.softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(out)

if __name__ == "__main__":
    import torch
    from src.models.segformer_22ch import build_segformer_22ch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segformer_22ch().to(dev)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck); model.eval()
    os.makedirs("outputs/cases_v3", exist_ok=True)
    res = {}
    for name, (pp, cp, sj) in CASES.items():
        if not (os.path.exists(pp) and os.path.exists(cp)):
            print("absent:", name); continue
        patches = np.load(pp, mmap_mode="r"); coords = np.load(cp)
        H, W = scene_shape(coords, sj)
        print(f"{name}: {len(coords)} patches, scene {H}x{W}")
        for zero in (True, False):
            prob = aggregate(run(model, patches, coords, zero, dev), coords, H, W)
            row = {"raw_px": int((prob > THR).sum()), "max_prob": round(float(prob.max()), 4)}
            for s in SIZES:
                n, mx = stats(prob, THR, s)
                row[f"px_min{s}"] = n; row[f"max_prob_min{s}"] = round(mx, 4)
            key = f"{name} | unseen channels {'zeroed' if zero else 'kept'}"
            res[key] = row
            print(f"  {key}: {row}")
            if zero:
                np.save(f"outputs/cases_v3/{name.split(' (')[0].replace(' ', '_')}_{'_'.join(name.split('(')[-1:]).strip(')')}_prob.npy".replace("__", "_"), prob.astype(np.float16))
    json.dump(res, open("outputs/cases_v3/cases_v3.json", "w"), indent=2)
