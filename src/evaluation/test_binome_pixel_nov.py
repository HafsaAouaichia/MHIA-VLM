"""
Anti-saturation test for a pixel-level binome landslide checkpoint on
November/Bologhine patches.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from src.models.mhia_vlm_detector import MHIAVLMDetectorV4


def load_model(path, device):
    model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(device)
    state = torch.load(path, map_location=device)
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    cleaned = {
        (k[6:] if k.startswith("model.") else k): v
        for k, v in state.items()
    }
    res = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded {path}")
    print(f"missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/binome_pixel_l4s.pt")
    parser.add_argument("--patches", default="data/nov_patches/nov_patches.npy")
    parser.add_argument("--coords", default="data/nov_patches/nov_coords.npy")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--height", type=int, default=4442)
    parser.add_argument("--width", type=int, default=3583)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = load_model(args.ckpt, device)
    patches = np.load(args.patches)
    coords = np.load(args.coords)
    print("patches", patches.shape, "coords", coords.shape)

    patch_maxes = []
    patch_means = []
    prob_map = np.zeros((args.height, args.width), dtype=np.float32)
    count = np.zeros((args.height, args.width), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(patches), args.batch_size):
            x = torch.from_numpy(patches[i:i + args.batch_size]).float().to(device)
            out = model(x, avail_mask=None)
            pr = torch.softmax(out["landslide_logits"], dim=1)[:, 1].cpu().numpy()
            patch_maxes.extend(pr.max(axis=(1, 2)).tolist())
            patch_means.extend(pr.mean(axis=(1, 2)).tolist())
            for j, (r, c) in enumerate(coords[i:i + args.batch_size]):
                prob_map[r:r + 128, c:c + 128] += pr[j]
                count[r:r + 128, c:c + 128] += 1

    count = np.where(count == 0, 1, count)
    prob_map = prob_map / count

    patch_maxes = np.asarray(patch_maxes)
    patch_means = np.asarray(patch_means)
    print("patch_max stats:",
          f"min={patch_maxes.min():.6f}",
          f"max={patch_maxes.max():.6f}",
          f"mean={patch_maxes.mean():.6f}",
          f"std={patch_maxes.std():.6f}")
    print("patch_mean stats:",
          f"min={patch_means.min():.6f}",
          f"max={patch_means.max():.6f}",
          f"mean={patch_means.mean():.6f}",
          f"std={patch_means.std():.6f}")
    for th in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        print(f"patch_max > {th}: {int((patch_maxes > th).sum())}")

    print("\nMosaic pixel coverage:")
    print("prob_map stats:",
          f"min={prob_map.min():.6f}",
          f"max={prob_map.max():.6f}",
          f"mean={prob_map.mean():.6f}",
          f"std={prob_map.std():.6f}")
    for th in [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]:
        px = int((prob_map > th).sum())
        print(f"pixels > {th}: {px:,} ({px / prob_map.size * 100:.4f}%)")

    mask = prob_map > 0.5
    h2, w2 = args.height // 2, args.width // 2
    print(f"Nord-Ouest: {int(mask[:h2, :w2].sum()):,}")
    print(f"Nord-Est:   {int(mask[:h2, w2:].sum()):,}")
    print(f"Sud-Ouest:  {int(mask[h2:, :w2].sum()):,}")
    print(f"Sud-Est:    {int(mask[h2:, w2:].sum()):,}")
    print(f"Bologhine zone: {int(mask[:1500, :1000].sum()):,}")

    top_idx = np.argsort(patch_maxes)[-20:][::-1]
    print("\nTop 20 patches by max probability:")
    for idx in top_idx:
        r, c = coords[idx]
        print(f"  patch {idx}: row={r} col={c} max={patch_maxes[idx]:.6f} mean={patch_means[idx]:.6f}")


if __name__ == "__main__":
    main()
