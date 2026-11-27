# finetune_modality_dropout.py
"""
Fine-tuning de best_segformer_flood_full.pt avec modality dropout (p=0.3).
Durée estimée : 2-4 heures sur RTX 3060.
Checkpoint produit : outputs/segformer_flood_modality_dropout.pt
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import json, time

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
CFG = {
    "checkpoint_in"  : "outputs/best_segformer_flood_full.pt",
    "checkpoint_out" : "outputs/segformer_flood_modality_dropout.pt",
    "data_dir"       : "data/flood_training",   # patches .npy
    "n_channels"     : 22,
    "patch_size"     : 128,
    "epochs"         : 30,           # Court — on part d'un bon checkpoint
    "lr_backbone"    : 6e-6,
    "lr_head"        : 6e-5,
    "batch_size"     : 8,
    "modality_dropout_p" : 0.30,     # 30% des batches → SAR only
    # Indices canaux optiques à masquer (Table 13 du mémoire)
    "optical_channels": list(range(5, 18)),  # B2..BSI + delta indices
    "patience"       : 10,
    "seed"           : 42,
}

# Canaux SAR (jamais masqués) : 0,1,2,3,4
# Canaux optiques (masqués p=0.3) : 5..17
# Canaux terrain (jamais masqués) : 18..21

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(CFG["seed"])
np.random.seed(CFG["seed"])

print(f"Device : {DEVICE}")
print(f"Config : dropout_p={CFG['modality_dropout_p']}, "
      f"epochs={CFG['epochs']}, lr_head={CFG['lr_head']}")


# ══════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════
class FloodDataset(Dataset):
    """
    Charge les patches Sen1Floods11 depuis .npy.
    Structure attendue :
        data/algiers_patches/train_patches.npy  (N, 22, 128, 128)
        data/algiers_patches/train_masks.npy    (N, 128, 128)  — 0/1
    Si absent, cherche le format générique algiers_patches.npy.
    """

    def __init__(self, data_dir: str, split: str = "train",
                 dropout_p: float = 0.3, optical_channels=None,
                 augment: bool = True):
        data_dir = Path(data_dir)
        self.dropout_p = dropout_p
        self.optical_channels = optical_channels or list(range(5, 18))
        self.augment = augment

        # Cherche les fichiers dans l'ordre de préférence
        candidates_x = [
            data_dir / f"{split}_patches.npy",
            data_dir / "algiers_patches.npy",
            data_dir / "patches.npy",
        ]
        candidates_y = [
            data_dir / f"{split}_masks.npy",
            data_dir / "algiers_masks.npy",
            data_dir / "masks.npy",
        ]

        self.X = self._load_first(candidates_x)
        self.Y = self._load_first(candidates_y)

        if self.Y is None:
            # Pas de masques → crée des masques synthétiques pour tester
            print("⚠ Masques non trouvés → masques synthétiques (test only)")
            self.Y = np.zeros(
                (len(self.X), CFG["patch_size"], CFG["patch_size"]),
                dtype=np.int64)

        print(f"  {split}: {len(self.X)} patches, "
              f"shape={self.X.shape}, "
              f"flood_ratio={self.Y.mean():.4f}")

    def _load_first(self, candidates):
        for p in candidates:
            if p.exists():
                print(f"  Loaded: {p}")
                return np.load(str(p))
        return None

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].copy()).float()
        y = torch.from_numpy(self.Y[idx].copy()).long()

        # ── Augmentation ────────────────────────────────────
        if self.augment:
            if torch.rand(1) > 0.5:
                x = torch.flip(x, [-1])
                y = torch.flip(y, [-1])
            if torch.rand(1) > 0.5:
                x = torch.flip(x, [-2])
                y = torch.flip(y, [-2])

        # ── Modality dropout ─────────────────────────────────
        # 30% des patches : on met les canaux optiques à 0
        apply_dropout = (torch.rand(1).item() < self.dropout_p)
        if apply_dropout:
            for c in self.optical_channels:
                x[c, :, :] = 0.0

        return x, y, torch.tensor(apply_dropout, dtype=torch.float32)


# ══════════════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════════════
def load_model(checkpoint_path: str, n_channels: int):
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b2",
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    # Remplace le premier patch embedding
    old = model.segformer.encoder.patch_embeddings[0].proj
    new = nn.Conv2d(n_channels, old.out_channels,
                    old.kernel_size, old.stride, old.padding)
    # Initialise les 3 premiers canaux depuis le pretrained
    nn.init.kaiming_normal_(new.weight)
    model.segformer.encoder.patch_embeddings[0].proj = new

    # Charge le checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))

    missing, unexpected = model.load_state_dict(state, strict=False)
    n_miss = len([k for k in missing
                  if "patch_embeddings.0.proj" not in k])
    print(f"  Missing (hors patch embedding): {n_miss}")
    print(f"  Unexpected: {len(unexpected)}")

    return model


# ══════════════════════════════════════════════════════════════
# LOSS
# ══════════════════════════════════════════════════════════════
class DiceFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, flood_weight=5.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.flood_weight = flood_weight

    def forward(self, logits, targets):
        # logits : (B, 2, H, W)
        # targets: (B, H, W)
        probs = torch.softmax(logits, dim=1)
        p_flood = probs[:, 1]  # (B, H, W)

        t = targets.float()

        # Dice loss
        smooth = 1.0
        inter = (p_flood * t).sum(dim=(-1, -2))
        dice = 1 - (2 * inter + smooth) / \
               (p_flood.sum(dim=(-1,-2)) + t.sum(dim=(-1,-2)) + smooth)

        # Focal loss
        p_t = p_flood * t + (1 - p_flood) * (1 - t)
        focal = -(1 - p_t) ** self.gamma * torch.log(p_t + 1e-8)
        # Pondération classe flood
        w = t * self.flood_weight + (1 - t) * 1.0
        focal = (focal * w).mean(dim=(-1, -2))

        return (self.alpha * dice + (1 - self.alpha) * focal).mean()


# ══════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(model, loader, device, mode="full"):
    """
    mode = 'full'     → tous les canaux
    mode = 'sar_only' → canaux optiques masqués
    """
    model.eval()
    total_inter = total_union = 0
    total_conf_flood = total_conf_noflood = 0
    n_flood_batches = n_noflood_batches = 0

    for x, y, was_dropout in loader:
        if mode == "sar_only":
            for c in CFG["optical_channels"]:
                x[:, c, :, :] = 0.0

        x, y = x.to(device), y.to(device)
        out = model(pixel_values=x)
        logits = F.interpolate(out.logits, size=(CFG["patch_size"],)*2,
                               mode="bilinear", align_corners=False)
        probs = torch.softmax(logits, dim=1)
        pred  = probs.argmax(dim=1)

        # IoU
        tp = ((pred == 1) & (y == 1)).sum().item()
        fp = ((pred == 1) & (y == 0)).sum().item()
        fn = ((pred == 0) & (y == 1)).sum().item()
        total_inter += tp
        total_union += tp + fp + fn

        # Confiance moyenne
        conf = probs.max(dim=1).values.mean().item()
        has_flood = (y == 1).any().item()
        if has_flood:
            total_conf_flood += conf
            n_flood_batches += 1
        else:
            total_conf_noflood += conf
            n_noflood_batches += 1

    iou  = total_inter / (total_union + 1e-8)
    conf_flood   = total_conf_flood / max(n_flood_batches, 1)
    conf_noflood = total_conf_noflood / max(n_noflood_batches, 1)
    conf_mean    = (total_conf_flood + total_conf_noflood) / \
                   max(n_flood_batches + n_noflood_batches, 1)

    return {"iou": iou, "conf_mean": conf_mean,
            "conf_flood": conf_flood, "conf_noflood": conf_noflood}


# ══════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════
def train():
    print("\n" + "="*60)
    print("FINE-TUNING WITH MODALITY DROPOUT")
    print("="*60)

    # ── Dataset ──────────────────────────────────────────────
    train_ds = FloodDataset(CFG["data_dir"], "train",
                            dropout_p=CFG["modality_dropout_p"],
                            optical_channels=CFG["optical_channels"])
    val_ds   = FloodDataset(CFG["data_dir"], "val",
                            dropout_p=0.0,   # pas de dropout en val
                            optical_channels=CFG["optical_channels"],
                            augment=False)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"],
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG["batch_size"],
                              shuffle=False, num_workers=2, pin_memory=True)

    # ── Model ────────────────────────────────────────────────
    print(f"\nChargement checkpoint : {CFG['checkpoint_in']}")
    model = load_model(CFG["checkpoint_in"], CFG["n_channels"]).to(DEVICE)

    # ── Optimizer (LR différencié backbone / head) ────────────
    backbone_params = [p for n, p in model.named_parameters()
                       if "segformer" in n]
    head_params     = [p for n, p in model.named_parameters()
                       if "decode_head" in n]
    optimizer = AdamW([
        {"params": backbone_params, "lr": CFG["lr_backbone"],
         "weight_decay": 1e-2},
        {"params": head_params,     "lr": CFG["lr_head"],
         "weight_decay": 1e-4},
    ])
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    criterion = DiceFocalLoss(alpha=0.5, gamma=2.0, flood_weight=5.0)

    # ── Baseline avant fine-tuning ────────────────────────────
    print("\n--- BASELINE (avant fine-tuning) ---")
    baseline_full = evaluate(model, val_loader, DEVICE, mode="full")
    baseline_sar  = evaluate(model, val_loader, DEVICE, mode="sar_only")
    print(f"Mode FULL     → IoU={baseline_full['iou']:.4f}  "
          f"conf={baseline_full['conf_mean']:.4f}")
    print(f"Mode SAR-only → IoU={baseline_sar['iou']:.4f}  "
          f"conf={baseline_sar['conf_mean']:.4f}")
    print(f"Réduction confiance baseline : "
          f"{baseline_full['conf_mean']-baseline_sar['conf_mean']:+.4f}")

    # ── Training ─────────────────────────────────────────────
    best_val_iou = 0.0
    patience_cnt = 0
    history = []

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        t0 = time.time()
        epoch_loss = 0.0
        n_dropout_batches = 0

        for x, y, was_dropout in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            n_dropout_batches += was_dropout.sum().item()

            optimizer.zero_grad()
            out = model(pixel_values=x)
            logits = F.interpolate(out.logits,
                                   size=(CFG["patch_size"],)*2,
                                   mode="bilinear", align_corners=False)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        # ── Validation ───────────────────────────────────────
        metrics_full = evaluate(model, val_loader, DEVICE, mode="full")
        metrics_sar  = evaluate(model, val_loader, DEVICE, mode="sar_only")

        delta_conf = (metrics_full["conf_mean"]
                      - metrics_sar["conf_mean"])

        row = {
            "epoch"         : epoch,
            "loss"          : round(epoch_loss / len(train_loader), 4),
            "iou_full"      : round(metrics_full["iou"], 4),
            "iou_sar"       : round(metrics_sar["iou"],  4),
            "conf_full"     : round(metrics_full["conf_mean"], 4),
            "conf_sar"      : round(metrics_sar["conf_mean"],  4),
            "delta_conf"    : round(delta_conf, 4),
            "n_dropout"     : int(n_dropout_batches),
            "elapsed_s"     : round(time.time() - t0, 1),
        }
        history.append(row)

        print(f"Ep {epoch:3d}/{CFG['epochs']} | "
              f"loss={row['loss']:.4f} | "
              f"IoU full={row['iou_full']:.4f} sar={row['iou_sar']:.4f} | "
              f"conf full={row['conf_full']:.4f} sar={row['conf_sar']:.4f} | "
              f"Δconf={row['delta_conf']:+.4f} | "
              f"dropout_batches={row['n_dropout']} | "
              f"{row['elapsed_s']}s")

        # ── Early stopping sur IoU full ──────────────────────
        if metrics_full["iou"] > best_val_iou:
            best_val_iou = metrics_full["iou"]
            patience_cnt = 0
            torch.save({
                "model_state_dict"   : model.state_dict(),
                "epoch"              : epoch,
                "iou_full"           : metrics_full["iou"],
                "iou_sar_only"       : metrics_sar["iou"],
                "conf_full"          : metrics_full["conf_mean"],
                "conf_sar_only"      : metrics_sar["conf_mean"],
                "delta_conf"         : delta_conf,
                "modality_dropout_p" : CFG["modality_dropout_p"],
                "optical_channels"   : CFG["optical_channels"],
                "config"             : CFG,
            }, CFG["checkpoint_out"])
            print(f"  ✓ Meilleur checkpoint sauvegardé "
                  f"(IoU={best_val_iou:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= CFG["patience"]:
                print(f"\nEarly stopping à l'epoch {epoch}")
                break

    # ── Résultats finaux ──────────────────────────────────────
    print("\n" + "="*60)
    print("RÉSULTATS FINAUX — POUR LE MÉMOIRE")
    print("="*60)
    best = sorted(history, key=lambda r: r["iou_full"])[-1]
    print(f"Meilleur epoch    : {best['epoch']}")
    print(f"IoU mode FULL     : {best['iou_full']:.4f}")
    print(f"IoU mode SAR-only : {best['iou_sar']:.4f}")
    print(f"Conf mode FULL    : {best['conf_full']:.4f}")
    print(f"Conf mode SAR-only: {best['conf_sar']:.4f}")
    print(f"Réduction conf    : {best['delta_conf']:+.4f} "
          f"({abs(best['delta_conf'])/best['conf_full']*100:.1f}%)")
    print(f"\nCheckpoint : {CFG['checkpoint_out']}")

    # Sauvegarde historique
    with open("outputs/dropout_training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print("Historique sauvegardé : outputs/dropout_training_history.json")


if __name__ == "__main__":
    train()