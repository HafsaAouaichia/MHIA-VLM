"""
Pixel-level fine-tuning of the MHIA-VLM binome landslide decoder.

Uses real Landslide4Sense masks, not patch-level pseudo-labels.
Input Landslide4Sense images are 14-channel H5 arrays:
B1-B12, slope, DEM. They are mapped to the 22-channel MHIA-VLM layout while
preserving the architecture contract. Missing SAR and temporal-delta channels
are explicitly filled with zeros.
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, ".")
from src.models.mhia_vlm_detector import MHIAVLMDetectorV4

EPS = 1e-6


def numeric_id(path):
    match = re.search(r"(\d+)", Path(path).stem)
    return match.group(1) if match else Path(path).stem


def h5_array(path, preferred_key):
    with h5py.File(path, "r") as h5:
        if preferred_key in h5:
            return h5[preferred_key][()]
        keys = list(h5.keys())
        if not keys:
            raise ValueError(f"empty h5 file: {path}")
        return h5[keys[0]][()]


def normalize_stack(stack):
    out = np.zeros_like(stack, dtype=np.float32)
    for c in range(stack.shape[0]):
        ch = stack[c].astype(np.float32)
        valid = np.isfinite(ch)
        if valid.any():
            mean = ch[valid].mean()
            std = ch[valid].std()
            if std > 1e-6:
                out[c] = np.clip((ch - mean) / (std + EPS), -5, 5)
    return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)


def curvature_from_dem(dem):
    d2z_dx2 = np.gradient(np.gradient(dem, axis=1), axis=1)
    d2z_dy2 = np.gradient(np.gradient(dem, axis=0), axis=0)
    return (d2z_dx2 + d2z_dy2).astype(np.float32)


def l4s_to_mhia_22ch(img):
    """
    Convert Landslide4Sense 14ch to the MHIA-VLM 22ch contract:
      0-4   SAR post/ratio/deltas: unavailable in L4S, set to zero
      5-17  optical post bands and spectral indices
      18-21 terrain channels from slope/DEM
    Landslide4Sense official order is B1-B12, slope, DEM.
    """
    if img.shape == (14, 128, 128):
        img = np.transpose(img, (1, 2, 0))
    if img.shape != (128, 128, 14):
        raise ValueError(f"unexpected L4S image shape: {img.shape}")

    b02 = img[:, :, 1].astype(np.float32)
    b03 = img[:, :, 2].astype(np.float32)
    b04 = img[:, :, 3].astype(np.float32)
    b08 = img[:, :, 7].astype(np.float32)
    b11 = img[:, :, 10].astype(np.float32)
    b12 = img[:, :, 11].astype(np.float32)
    slope = img[:, :, 12].astype(np.float32)
    dem = img[:, :, 13].astype(np.float32)

    ndwi = (b03 - b08) / (b03 + b08 + EPS)
    mndwi = (b03 - b11) / (b03 + b11 + EPS)
    ndvi = (b08 - b04) / (b08 + b04 + EPS)
    bsi = ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + EPS)

    slope_rad = np.deg2rad(np.clip(slope, 0.1, 89.9))
    twi = np.log(100.0 / (np.tan(slope_rad) + EPS)).astype(np.float32)
    flow_acc = np.full_like(slope, 100.0, dtype=np.float32)
    curvature = curvature_from_dem(dem)
    zeros = np.zeros_like(b02, dtype=np.float32)

    stack = np.stack([
        zeros,     # 0  VV post unavailable
        zeros,     # 1  VH post unavailable
        zeros,     # 2  VV/VH ratio unavailable
        zeros,     # 3  delta VV unavailable
        zeros,     # 4  delta VH unavailable
        b02,       # 5  B02 Blue
        b03,       # 6  B03 Green
        b04,       # 7  B04 Red
        b08,       # 8  B08 NIR
        b11,       # 9  B11 SWIR-1
        b12,       # 10 B12 SWIR-2
        ndwi,      # 11 NDWI
        mndwi,     # 12 MNDWI
        ndvi,      # 13 NDVI
        bsi,       # 14 BSI
        zeros,     # 15 delta NDWI unavailable
        zeros,     # 16 delta NDVI unavailable
        zeros,     # 17 delta BSI unavailable
        slope,     # 18 Slope
        twi,       # 19 TWI
        flow_acc,  # 20 Flow accumulation proxy
        curvature, # 21 Curvature from DEM
    ], axis=0).astype(np.float32)
    return normalize_stack(stack)


def build_pairs(root, split):
    image_dir = Path(root) / "images" / split
    mask_dir = Path(root) / "annotations" / split
    image_by_id = {numeric_id(p): p for p in glob.glob(str(image_dir / "*.h5"))}
    mask_by_id = {
        numeric_id(p): p
        for p in glob.glob(str(mask_dir / "mask_*.h5"))
    }

    pairs = []
    skipped = 0
    for idx, img_path in sorted(image_by_id.items(), key=lambda kv: int(kv[0])):
        mask_path = mask_by_id.get(idx)
        if mask_path is None:
            skipped += 1
            continue
        try:
            with h5py.File(mask_path, "r") as h5:
                if "mask" not in h5:
                    skipped += 1
                    continue
        except OSError:
            skipped += 1
            continue
        pairs.append((img_path, mask_path))
    return pairs, skipped


class Landslide4SenseBinomeDataset(Dataset):
    def __init__(self, root, split, max_items=None):
        pairs, skipped = build_pairs(root, split)
        if max_items:
            pairs = pairs[:max_items]
        if not pairs:
            raise RuntimeError(f"No usable pairs found for split={split}")
        self.pairs = pairs
        self.skipped = skipped
        self.pos_fracs = []
        for _, mask_path in tqdm(pairs, desc=f"Indexing {split}", leave=False):
            mask = h5_array(mask_path, "mask")
            self.pos_fracs.append(float((mask > 0).mean()))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = h5_array(img_path, "img").astype(np.float32)
        mask = h5_array(mask_path, "mask").astype(np.int64)
        mask = (mask > 0).astype(np.int64)

        x = l4s_to_mhia_22ch(img)
        return torch.from_numpy(x), torch.from_numpy(mask)


class DiceFocalLoss(nn.Module):
    def __init__(self, ce_weight=(1.0, 10.0), dice_weight=0.5, gamma=2.0):
        super().__init__()
        self.register_buffer("ce_weight", torch.tensor(ce_weight, dtype=torch.float32))
        self.dice_weight = dice_weight
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.ce_weight, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma * ce).mean()

        prob = torch.softmax(logits, dim=1)[:, 1]
        target_f = target.float()
        inter = (prob * target_f).sum(dim=(1, 2))
        denom = prob.sum(dim=(1, 2)) + target_f.sum(dim=(1, 2))
        dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0))
        return self.dice_weight * dice.mean() + (1.0 - self.dice_weight) * focal


def load_initial_weights(model, ckpt_path, device):
    if not ckpt_path or not os.path.exists(ckpt_path):
        print("No initial checkpoint found; training from initialized weights.")
        return
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cleaned = {
        (k[6:] if k.startswith("model.") else k): v
        for k, v in state.items()
    }
    res = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded initial checkpoint: {ckpt_path}")
    print(f"  missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")


def set_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad = mode == "all"
    if mode == "decoder":
        for module in [model.ls_decoder]:
            for p in module.parameters():
                p.requires_grad = True
    elif mode == "decoder_fusion":
        for module in [model.ls_decoder, model.fusion_sar, model.fusion_ter, model.ter_encoder]:
            for p in module.parameters():
                p.requires_grad = True


def metrics_from_logits(logits, target, threshold=0.5):
    prob = torch.softmax(logits, dim=1)[:, 1]
    pred = prob > threshold
    target_b = target.bool()
    tp = (pred & target_b).sum().float()
    fp = (pred & ~target_b).sum().float()
    fn = (~pred & target_b).sum().float()
    tn = (~pred & ~target_b).sum().float()
    iou = tp / (tp + fp + fn + 1e-6)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    return {
        "iou": iou.item(),
        "f1": f1.item(),
        "recall": recall.item(),
        "precision": precision.item(),
        "acc": acc.item(),
    }


def evaluate(model, loader, criterion, device, max_batches=None):
    model.eval()
    losses = []
    totals = {"iou": 0, "f1": 0, "recall": 0, "precision": 0, "acc": 0}
    n = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(tqdm(loader, desc="Val", leave=False)):
            x, y = x.to(device), y.to(device)
            out = model(x, avail_mask=None)
            logits = out["landslide_logits"]
            loss = criterion(logits, y)
            losses.append(loss.item())
            m = metrics_from_logits(logits, y)
            for key in totals:
                totals[key] += m[key]
            n += 1
            if max_batches and batch_idx + 1 >= max_batches:
                break
    return {"loss": float(np.mean(losses)), **{k: v / max(n, 1) for k, v in totals.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/landslide4sense")
    parser.add_argument("--init", default="outputs/landslide_model.pth")
    parser.add_argument("--out", default="checkpoints/binome_pixel_l4s.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--trainable", choices=["decoder", "decoder_fusion", "all"], default="decoder_fusion")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = Landslide4SenseBinomeDataset(args.data_root, "train", args.max_train)
    val_ds = Landslide4SenseBinomeDataset(args.data_root, "validation", args.max_val)
    print(f"Train pairs: {len(train_ds)} skipped={train_ds.skipped}")
    print(f"Val pairs:   {len(val_ds)} skipped={val_ds.skipped}")
    print(f"Train positive pixel mean: {np.mean(train_ds.pos_fracs):.5f}")
    print(f"Val positive pixel mean:   {np.mean(val_ds.pos_fracs):.5f}")

    sample_weights = [1.0 + 10.0 * min(frac * 20.0, 1.0) for frac in train_ds.pos_fracs]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(device)
    load_initial_weights(model, args.init, device)
    set_trainable(model, args.trainable)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    criterion = DiceFocalLoss(ce_weight=(1.0, 10.0), dice_weight=0.6, gamma=2.0).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_iou = -1.0
    history = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                out = model(x, avail_mask=None)
                loss = criterion(out["landslide_logits"], y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}")

        val = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **val}
        history.append(row)
        print(
            f"Epoch {epoch:02d} | train_loss={row['train_loss']:.4f} "
            f"| val_loss={val['loss']:.4f} | IoU={val['iou']:.4f} "
            f"| F1={val['f1']:.4f} | P={val['precision']:.4f} | R={val['recall']:.4f}"
        )
        if val["iou"] > best_iou:
            best_iou = val["iou"]
            torch.save(model.state_dict(), args.out)
            with open(str(Path(args.out).with_suffix(".json")), "w", encoding="utf-8") as f:
                json.dump({"best_iou": best_iou, "args": vars(args), "history": history}, f, indent=2)
            print(f"  saved best checkpoint: {args.out}")


if __name__ == "__main__":
    main()
