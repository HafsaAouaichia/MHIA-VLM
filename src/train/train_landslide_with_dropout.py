# src/train/train_landslide_with_dropout.py
"""
Entraînement SegFormer-Landslide-22ch avec modality dropout (p=0.3)
Identique au script flood + adaptations landslide.
"""
import sys, os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import time, json

from src.models.segformer_22ch import build_segformer_22ch

# ── Config ────────────────────────────────────────────────
CFG = {
    "checkpoint_in"      : "checkpoints/best_segformer_hardneg.pth",
    "checkpoint_out"     : "outputs/best_segformer_landslide_dropout.pt",
    "data_dir"           : "data/l4s_patches",
    "batch_size"         : 8,
    "epochs"             : 120,
    "lr_backbone"        : 6e-6,
    "lr_head"            : 6e-5,
    "weight_decay"       : 0.01,
    "patience"           : 25,
    "num_workers"        : 0,
    "modality_dropout_p" : 0.30,
    "optical_channels"   : list(range(5, 18)),
    "positive_weight"    : 5,    # WeightedRandomSampler ×5 patches positifs
    "focal_weight"       : 10.0, # Poids classe landslide dans FocalLoss
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)
print(f"Device : {DEVICE}")


# ── Loss ──────────────────────────────────────────────────
class DiceFocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0, pos_weight=10.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def dice_loss(self, pred, target):
        pred   = torch.softmax(pred, dim=1)[:, 1]
        target = target.float()
        inter  = (pred * target).sum()
        smooth = 1.0
        return 1 - (2*inter + smooth) / (pred.sum() + target.sum() + smooth)

    def focal_loss(self, pred, target):
        weight = torch.tensor([1.0, self.pos_weight], device=pred.device)
        ce  = F.cross_entropy(pred, target, weight=weight, reduction='none')
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def forward(self, pred, target):
        if pred.shape[-1] != target.shape[-1]:
            pred = F.interpolate(pred, size=target.shape[-2:],
                                 mode='bilinear', align_corners=False)
        return self.alpha * self.dice_loss(pred, target) + \
               (1 - self.alpha) * self.focal_loss(pred, target)


# ── Dataset ───────────────────────────────────────────────
class LandslideDataset(Dataset):
    def __init__(self, patches, masks, dropout_p=0.0,
                 optical_channels=None, augment=False):
        self.X  = patches
        self.Y  = masks
        self.dropout_p = dropout_p
        self.opt_ch    = optical_channels or list(range(5, 18))
        self.augment   = augment

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].copy()).float()
        y = torch.from_numpy(self.Y[idx].copy()).long()

        if self.augment:
            if torch.rand(1) > 0.5:
                x = torch.flip(x, [-1]); y = torch.flip(y, [-1])
            if torch.rand(1) > 0.5:
                x = torch.flip(x, [-2]); y = torch.flip(y, [-2])
            if torch.rand(1) > 0.5:
                k = torch.randint(1, 4, (1,)).item()
                x = torch.rot90(x, k, [-2, -1])
                y = torch.rot90(y, k, [-2, -1])

        if torch.rand(1).item() < self.dropout_p:
            for c in self.opt_ch:
                x[c, :, :] = 0.0

        return x, y


# ── Métriques ─────────────────────────────────────────────
def compute_iou(logits, labels, patch_size=128):
    logits_up = F.interpolate(logits, size=(patch_size, patch_size),
                               mode='bilinear', align_corners=False)
    preds = logits_up.argmax(dim=1)
    tp = ((preds==1) & (labels==1)).sum().float()
    fp = ((preds==1) & (labels==0)).sum().float()
    fn = ((preds==0) & (labels==1)).sum().float()
    return (tp / (tp+fp+fn+1e-6)).item(), \
           (2*tp / (2*tp+fp+fn+1e-6)).item()


@torch.no_grad()
def evaluate(model, loader, sar_only=False, opt_ch=None):
    model.eval()
    all_iou, all_f1, all_conf = [], [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if sar_only:
            for c in opt_ch:
                x[:, c, :, :] = 0.0
        logits = model(pixel_values=x).logits
        iou, f1 = compute_iou(logits, y)
        all_iou.append(iou); all_f1.append(f1)
        probs = torch.softmax(
            F.interpolate(logits, size=(128,128),
                          mode='bilinear', align_corners=False), dim=1)
        all_conf.append(probs.max(dim=1).values.mean().item())
    return np.mean(all_iou), np.mean(all_f1), np.mean(all_conf)


# ── Chargement données ────────────────────────────────────
print("Chargement données Landslide4Sense...")
data_dir = CFG["data_dir"]

all_patches = np.load(f"{data_dir}/l4s_patches.npy", mmap_mode='r')
all_masks   = np.load(f"{data_dir}/l4s_masks.npy",   mmap_mode='r')

print(f"Total : {len(all_patches)} patches, "
      f"shape={all_patches.shape}, "
      f"flood_ratio={all_masks.mean():.4f}")

# Split 70/15/15 reproductible
n = len(all_patches)
idx = np.random.permutation(n)
n_train = int(0.70 * n)
n_val   = int(0.15 * n)

idx_train = idx[:n_train]
idx_val   = idx[n_train:n_train+n_val]
idx_test  = idx[n_train+n_val:]

X_train = all_patches[idx_train]
Y_train = all_masks[idx_train]
X_val   = all_patches[idx_val]
Y_val   = all_masks[idx_val]
X_test  = all_patches[idx_test]
Y_test  = all_masks[idx_test]

print(f"Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
print(f"Flood ratio train={Y_train.mean():.4f}")

# WeightedRandomSampler — ×5 patches positifs
has_pos  = (Y_train.reshape(len(Y_train), -1).max(axis=1) > 0).astype(float)
weights  = np.where(has_pos, CFG["positive_weight"], 1.0)
sampler  = WeightedRandomSampler(
    torch.from_numpy(weights).float(), len(weights), replacement=True)

train_ds = LandslideDataset(X_train, Y_train,
                             dropout_p=CFG["modality_dropout_p"],
                             optical_channels=CFG["optical_channels"],
                             augment=True)
val_ds   = LandslideDataset(X_val, Y_val,   augment=False)
test_ds  = LandslideDataset(X_test, Y_test, augment=False)

train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                          sampler=sampler, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=CFG["batch_size"],
                          shuffle=False, num_workers=0)


# ── Modèle ────────────────────────────────────────────────
print(f"\nChargement checkpoint : {CFG['checkpoint_in']}")
model = build_segformer_22ch().to(DEVICE)

ckpt_raw = torch.load(CFG["checkpoint_in"],
                       map_location="cpu", weights_only=False)
state = ckpt_raw.get("model_state_dict",
        ckpt_raw.get("model", ckpt_raw))
missing, unexpected = model.load_state_dict(state, strict=False)
print(f"Missing: {len(missing)} | Unexpected: {len(unexpected)}")

criterion = DiceFocalLoss(alpha=0.6, gamma=2.0,
                           pos_weight=CFG["focal_weight"])
optimizer = AdamW([
    {"params": list(model.segformer.parameters()),
     "lr": CFG["lr_backbone"], "weight_decay": CFG["weight_decay"]},
    {"params": list(model.decode_head.parameters()),
     "lr": CFG["lr_head"], "weight_decay": 1e-4},
])
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                               patience=8, min_lr=1e-7)


# ── Baseline ─────────────────────────────────────────────
print("\n--- BASELINE (avant entraînement) ---")
iou_f, f1_f, cf = evaluate(model, val_loader,
                             sar_only=False, opt_ch=CFG["optical_channels"])
iou_s, f1_s, cs = evaluate(model, val_loader,
                             sar_only=True,  opt_ch=CFG["optical_channels"])
print(f"Mode FULL     → IoU={iou_f:.4f} F1={f1_f:.4f} conf={cf:.4f}")
print(f"Mode SAR-only → IoU={iou_s:.4f} F1={f1_s:.4f} conf={cs:.4f}")
print(f"Δconf baseline : {cf-cs:+.4f}")


# ── Boucle ────────────────────────────────────────────────
best_val_iou   = 0.0
patience_count = 0
history        = []
opt_ch         = CFG["optical_channels"]

print(f"\n{'Ep':>4} | {'TrLoss':>8} | {'IoU_F':>7} | {'IoU_S':>7} | "
      f"{'F1':>6} | {'Δconf':>7} | {'Time':>6}")
print("-" * 70)

for epoch in range(1, CFG["epochs"]+1):
    t0 = time.time()
    model.train()
    losses = []

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(pixel_values=x).logits
        loss   = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

    tr_loss = np.mean(losses)

    iou_f, f1_f, cf = evaluate(model, val_loader,
                                 sar_only=False, opt_ch=opt_ch)
    iou_s, f1_s, cs = evaluate(model, val_loader,
                                 sar_only=True,  opt_ch=opt_ch)
    delta = cf - cs
    scheduler.step(iou_f)
    elapsed = time.time() - t0

    row = {"epoch": epoch, "train_loss": round(tr_loss,4),
           "iou_full": round(iou_f,4), "iou_sar": round(iou_s,4),
           "f1_full": round(f1_f,4), "conf_full": round(cf,4),
           "conf_sar": round(cs,4), "delta_conf": round(delta,4)}
    history.append(row)

    best_mark = ""
    if iou_f > best_val_iou:
        best_val_iou = iou_f
        patience_count = 0
        best_mark = " *** BEST"
        torch.save({
            "model_state_dict"   : model.state_dict(),
            "epoch"              : epoch,
            "val_iou"            : iou_f,
            "iou_sar_only"       : iou_s,
            "conf_full"          : cf,
            "conf_sar_only"      : cs,
            "delta_conf"         : delta,
            "modality_dropout_p" : CFG["modality_dropout_p"],
            "config"             : CFG,
        }, CFG["checkpoint_out"])
    else:
        patience_count += 1
        if patience_count >= CFG["patience"]:
            print(f"\nEarly stopping epoch {epoch}")
            break

    print(f"{epoch:>4} | {tr_loss:>8.4f} | {iou_f:>7.4f} | {iou_s:>7.4f} | "
          f"{f1_f:>6.3f} | {delta:>+7.4f} | {elapsed:>5.1f}s{best_mark}")


# ── Test set ─────────────────────────────────────────────
print("\nEvaluation test set...")
ckpt = torch.load(CFG["checkpoint_out"], map_location="cpu",
                   weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])

iou_test_f,  f1_test_f,  _ = evaluate(model, test_loader,
                                        sar_only=False, opt_ch=opt_ch)
iou_test_s,  f1_test_s,  _ = evaluate(model, test_loader,
                                        sar_only=True,  opt_ch=opt_ch)

print("\n" + "="*55)
print("   RÉSULTATS TEST SET — POUR LE MÉMOIRE")
print("="*55)
print(f"   IoU  mode complet  : {iou_test_f:.4f}")
print(f"   F1   mode complet  : {f1_test_f:.4f}")
print(f"   IoU  mode SAR-only : {iou_test_s:.4f}")
print(f"   F1   mode SAR-only : {f1_test_s:.4f}")
print(f"   Dégradation IoU    : "
      f"{iou_test_f-iou_test_s:+.4f} "
      f"({(iou_test_f-iou_test_s)/iou_test_f*100:.1f}%)")
print(f"   Best epoch         : {ckpt['epoch']}")
print(f"   Δconf (val)        : {ckpt['delta_conf']:+.4f}")
print("="*55)

os.makedirs("outputs/results", exist_ok=True)
results = {
    "model"            : "SegFormer-Landslide-22ch-ModalityDropout",
    "dropout_p"        : CFG["modality_dropout_p"],
    "test_iou_full"    : round(iou_test_f, 4),
    "test_f1_full"     : round(f1_test_f,  4),
    "test_iou_sar"     : round(iou_test_s, 4),
    "test_f1_sar"      : round(f1_test_s,  4),
    "best_val_iou"     : round(best_val_iou, 4),
    "best_epoch"       : ckpt["epoch"],
    "delta_conf_val"   : round(ckpt["delta_conf"], 4),
}
with open("outputs/results/results_landslide_dropout.json", "w") as f:
    json.dump(results, f, indent=2)
with open("outputs/results/landslide_dropout_history.json", "w") as f:
    json.dump(history, f, indent=2)
print("Résultats sauvegardés.")