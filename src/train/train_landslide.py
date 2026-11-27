"""
=============================================================================
MHIA-VLM — Ré-entraînement Détection Glissements de Terrain (C2)
=============================================================================
Corrections appliquées (bugs P1-P5 documentés dans le mémoire) :
  P1 : Ordre optimizer.step() / backward() corrigé
  P2 : scheduler.step() appelé UNE SEULE FOIS par epoch
  P3 : Définition dupliquée de l'optimizer supprimée
  P4 : BatchNorm désactivé explicitement pendant MC Dropout (inférence)
  P5 : Variable non définie pour cas Jijel → déclaration ajoutée

Architecture  : SegFormer-B2
Dataset       : Landslide4Sense (fichiers concaténés patches.npy + masks.npy)
GPU cible     : RTX 3060 6 GB
=============================================================================
"""

import os
import sys
import time
import random
import logging
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

import albumentations as A
from albumentations.pytorch import ToTensorV2

from transformers import SegformerForSemanticSegmentation, SegformerConfig
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION CENTRALE
# ─────────────────────────────────────────────────────────────────────────────
def get_config():
    cfg = argparse.Namespace(
        # ── Données ──────────────────────────────────────────────────────────
        data_root       = r"C:\Users\msi\Documents\work\mhia\mhia-vlm\data\landslide4sense",
        output_dir      = r"C:\Users\msi\Documents\work\mhia\mhia-vlm\checkpoints\landslide_v2",

        # ── Canaux ───────────────────────────────────────────────────────────
        # 22 = pipeline unifié déployé (L6)
        # 14 = meilleur benchmark (L5, IoU=0.542)
        n_channels      = 22,

        # ── Architecture ─────────────────────────────────────────────────────
        model_name      = "nvidia/mit-b2",
        num_labels      = 2,
        patch_size      = 128,
        stride          = 64,

        # ── Entraînement ─────────────────────────────────────────────────────
        epochs          = 120,
        batch_size      = 8,       # RTX 3060 6GB : 8 est sûr avec AMP
        num_workers     = 4,
        pin_memory      = True,

        # ── Optimiseur — LR différencié ─────────────────────────────────────
        lr_backbone     = 6e-5,    # SegFormer encoder
        lr_head         = 6e-4,    # Decode head (10× plus élevé)
        weight_decay    = 0.01,

        # ── Scheduler ────────────────────────────────────────────────────────
        scheduler_T0    = 30,      # Premier restart après 30 epochs
        scheduler_T_mult= 2,       # Doublement des cycles

        # ── Perte ────────────────────────────────────────────────────────────
        dice_weight     = 0.5,
        focal_weight    = 0.5,
        focal_gamma     = 2.0,
        focal_alpha     = 0.75,    # Classe minoritaire (glissements)

        # ── Modality Dropout (C2) ────────────────────────────────────────────
        modality_dropout_prob = 0.3,
        # Indices des canaux optiques dans le stack 22ch
        # [2,3,4,5,6,7] = B2,B3,B4,B8,B11,B12 (canaux 2–7 dans le stack)
        optical_channel_indices = list(range(2, 8)),

        # ── Sauvegarde ───────────────────────────────────────────────────────
        save_every      = 10,
        early_stop_patience = 20,

        # ── Reproductibilité ─────────────────────────────────────────────────
        seed            = 42,

        # ── AMP (mixed precision) ────────────────────────────────────────────
        use_amp         = True,

        # ── MC Dropout pour UQ ───────────────────────────────────────────────
        mc_dropout_samples = 10,
        sar_only_confidence_penalty = 0.45,
        min_confidence_sar_only     = 0.40,

        # ── Split train/val ──────────────────────────────────────────────────
        train_ratio     = 0.8,
    )
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCTIBILITÉ
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(output_dir: str) -> logging.Logger:
    os.makedirs(output_dir, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(output_dir, f"train_{ts}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ]
    )
    return logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET — Landslide4Sense (fichiers concaténés)
# ─────────────────────────────────────────────────────────────────────────────
class Landslide4SenseDataset(Dataset):
    """
    Dataset pour Landslide4Sense avec fichiers concaténés.
    Structure attendue :
        processed/
            patches.npy  → (N, H, W, C) ou (N, C, H, W)
            masks.npy    → (N, H, W)
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        n_channels: int = 22,
        transform=None,
        modality_dropout_prob: float = 0.0,
        optical_channel_indices: list = None,
        train_ratio: float = 0.8,
        seed: int = 42,
    ):
        super().__init__()
        self.split = split
        self.n_ch = n_channels
        self.transform = transform
        self.dropout_p = modality_dropout_prob
        self.optical_idx = optical_channel_indices or list(range(2, 8))
        
        data_path = Path(data_root)
        processed_dir = data_path / "processed"
        
        patches_path = processed_dir / "patches.npy"
        masks_path = processed_dir / "masks.npy"
        
        if not patches_path.exists():
            raise FileNotFoundError(f"Fichier non trouvé : {patches_path}")
        if not masks_path.exists():
            raise FileNotFoundError(f"Fichier non trouvé : {masks_path}")
        
        logger = logging.getLogger(__name__)
        logger.info(f"Chargement de {patches_path}...")
        self.patches = np.load(patches_path)
        logger.info(f"Chargement de {masks_path}...")
        self.masks = np.load(masks_path)
        
        # Vérifier les dimensions
        if self.patches.ndim != 4:
            raise ValueError(f"patches.npy doit être 4D, shape actuelle : {self.patches.shape}")
        
        # Si les patches sont en (N, C, H, W) -> (N, H, W, C)
        if self.patches.shape[1] < self.patches.shape[2] and self.patches.shape[1] < self.patches.shape[3]:
            self.patches = self.patches.transpose(0, 2, 3, 1)
            logger.info(f"Transposé patches de (N,C,H,W) à (N,H,W,C)")
        
        # Si les masques sont en (N, 1, H, W) -> (N, H, W)
        if self.masks.ndim == 4:
            self.masks = self.masks.squeeze(1)
        
        # Vérifier que le nombre d'échantillons correspond
        assert len(self.patches) == len(self.masks), \
            f"Mismatch : {len(self.patches)} patches vs {len(self.masks)} masks"
        
        # Créer les indices pour train/val
        n_samples = len(self.patches)
        indices = np.arange(n_samples)
        np.random.seed(seed)
        np.random.shuffle(indices)
        
        split_idx = int(n_samples * train_ratio)
        if split == "train":
            self.indices = indices[:split_idx]
        elif split == "val":
            self.indices = indices[split_idx:]
        else:
            self.indices = indices
        
        logger.info(f"Dataset [{split}] — {len(self.indices)} échantillons, {n_channels} canaux")
        logger.info(f"  Shape patches : {self.patches.shape}")
        logger.info(f"  Shape masks   : {self.masks.shape}")

    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        
        # Charger l'image et le masque
        img = self.patches[actual_idx].copy()  # (H, W, C)
        mask = self.masks[actual_idx].copy()   # (H, W)
        
        # Extension canaux si nécessaire (14 -> 22)
        if img.shape[-1] == 14 and self.n_ch == 22:
            img = self._extend_to_22ch(img)
        elif img.shape[-1] > self.n_ch:
            img = img[..., :self.n_ch]
        
        # Normalisation robuste
        img = self._safe_normalize(img)
        
        # ── MODALITY DROPOUT (C2) : Masque les canaux optiques ──────────────
        if self.dropout_p > 0 and self.split == "train":
            img = self._apply_modality_dropout(img)
        
        # Appliquer les transformations
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float()
            mask = torch.from_numpy(mask).long()
        
        return img, mask
    
    def _extend_to_22ch(self, arr14: np.ndarray) -> np.ndarray:
        """Étend 14 canaux -> 22 canaux."""
        H, W, _ = arr14.shape
        zeros = np.zeros((H, W, 8), dtype=np.float32)
        return np.concatenate([arr14, zeros], axis=-1)
    
    def _safe_normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalisation robuste canal par canal."""
        out = np.zeros_like(arr, dtype=np.float32)
        for c in range(arr.shape[-1]):
            ch = arr[..., c].copy()
            ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
            mask_finite = np.isfinite(ch)
            if mask_finite.sum() < 10:
                out[..., c] = 0.0
                continue
            mu = ch[mask_finite].mean()
            sig = ch[mask_finite].std() + 1e-8
            ch = (ch - mu) / sig
            ch = np.clip(ch, -5.0, 5.0)
            out[..., c] = ch
        return out
    
    def _apply_modality_dropout(self, arr: np.ndarray) -> np.ndarray:
        """
        MODALITY DROPOUT (C2) : Masque les canaux optiques avec probabilité p.
        Entraîne le modèle à fonctionner en mode SAR-only.
        """
        if np.random.random() < self.dropout_p:
            arr = arr.copy()
            for idx in self.optical_idx:
                if idx < arr.shape[-1]:
                    arr[..., idx] = 0.0
        return arr


# ─────────────────────────────────────────────────────────────────────────────
# AUGMENTATIONS
# ─────────────────────────────────────────────────────────────────────────────
def get_transforms(split: str, patch_size: int = 128):
    if split == "train":
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, 
                scale_limit=0.1,
                rotate_limit=15, 
                p=0.4
            ),
            A.ElasticTransform(
                alpha=30, 
                sigma=5, 
                p=0.2
            ),
            A.CoarseDropout(
                max_holes=4,
                max_height=16,
                max_width=16,
                fill_value=0,
                p=0.2
            ),
            A.GaussianBlur(blur_limit=3, p=0.1),
            A.RandomCrop(height=patch_size, width=patch_size, p=1.0),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.CenterCrop(height=patch_size, width=patch_size, p=1.0),
            ToTensorV2(),
        ])


# ─────────────────────────────────────────────────────────────────────────────
# MODÈLE — SegFormer-B2 adapté N canaux
# ─────────────────────────────────────────────────────────────────────────────
def build_model(n_channels: int, num_labels: int, pretrained: bool = True):
    """
    Construit SegFormer-B2 avec adaptation du premier patch embedding
    pour accepter n_channels canaux (au lieu de 3 RGB).
    """
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b2",
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        )
    else:
        config = SegformerConfig.from_pretrained("nvidia/mit-b2")
        config.num_labels = num_labels
        model = SegformerForSemanticSegmentation(config)

    # Adapter le premier patch embedding (3 → n_channels)
    old_proj = model.segformer.encoder.patch_embeddings[0].proj
    new_proj = nn.Conv2d(
        in_channels=n_channels,
        out_channels=old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        bias=old_proj.bias is not None,
    )

    if pretrained and n_channels >= 3:
        with torch.no_grad():
            new_proj.weight[:, :3, :, :] = old_proj.weight
            if n_channels > 3:
                mean_weight = old_proj.weight.mean(dim=1, keepdim=True)
                new_proj.weight[:, 3:, :, :] = mean_weight.expand(
                    -1, n_channels - 3, -1, -1
                )
            if old_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)

    model.segformer.encoder.patch_embeddings[0].proj = new_proj
    return model


# ─────────────────────────────────────────────────────────────────────────────
# FONCTIONS DE PERTE
# ─────────────────────────────────────────────────────────────────────────────
class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        pred = probs[:, 1, :, :]
        gt = (targets == 1).float()

        inter = (pred * gt).sum(dim=(1, 2))
        union = pred.sum(dim=(1, 2)) + gt.sum(dim=(1, 2))

        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=logits.device),
            torch.tensor(1.0 - self.alpha, device=logits.device),
        )
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = alpha_t * (1 - pt) ** self.gamma * ce
        return loss.mean()


class CombinedLoss(nn.Module):
    def __init__(self, dice_w: float = 0.5, focal_w: float = 0.5,
                 focal_gamma: float = 2.0, focal_alpha: float = 0.75):
        super().__init__()
        self.dice_w = dice_w
        self.focal_w = focal_w
        self.dice = DiceLoss()
        self.focal = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (self.dice_w * self.dice(logits, targets) +
                self.focal_w * self.focal(logits, targets))


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRIQUES
# ─────────────────────────────────────────────────────────────────────────────
class MetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        preds = logits.argmax(dim=1)
        preds = preds.view(-1)
        targets = targets.view(-1)

        self.tp += ((preds == 1) & (targets == 1)).sum().item()
        self.fp += ((preds == 1) & (targets == 0)).sum().item()
        self.fn += ((preds == 0) & (targets == 1)).sum().item()
        self.tn += ((preds == 0) & (targets == 0)).sum().item()

    @property
    def iou(self) -> float:
        denom = self.tp + self.fp + self.fn
        return self.tp / (denom + 1e-8)

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / (denom + 1e-8)

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / (denom + 1e-8)

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / (denom + 1e-8)

    def summary(self) -> dict:
        return {
            "IoU": self.iou,
            "F1": self.f1,
            "Precision": self.precision,
            "Recall": self.recall,
        }


# ─────────────────────────────────────────────────────────────────────────────
# UPSAMPLING DE LA SORTIE SEGFORMER → taille originale
# ─────────────────────────────────────────────────────────────────────────────
def upsample_logits(logits: torch.Tensor, target_size: tuple) -> torch.Tensor:
    return F.interpolate(
        logits,
        size=target_size,
        mode="bilinear",
        align_corners=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# BOUCLE D'ENTRAÎNEMENT — 1 EPOCH
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(
    model, loader, optimizer, criterion,
    scaler, device, logger, epoch
) -> dict:
    model.train()
    tracker = MetricTracker()
    total_loss = 0.0
    n_batches = len(loader)

    for batch_idx, (imgs, masks) in enumerate(loader):
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        # FIX P1 : ordre correct backward → step
        optimizer.zero_grad()

        with autocast(enabled=scaler is not None):
            outputs = model(pixel_values=imgs)
            logits = outputs.logits
            logits = upsample_logits(logits, masks.shape[-2:])
            loss = criterion(logits, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()
        tracker.update(logits.detach(), masks)

        if batch_idx % 20 == 0:
            logger.info(
                f"  Epoch {epoch:03d} | Batch {batch_idx:04d}/{n_batches} "
                f"| Loss {loss.item():.4f} | IoU {tracker.iou:.4f}"
            )

    metrics = tracker.summary()
    metrics["loss"] = total_loss / n_batches
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# BOUCLE DE VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device) -> dict:
    model.eval()
    tracker = MetricTracker()
    total_loss = 0.0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        outputs = model(pixel_values=imgs)
        logits = outputs.logits
        logits = upsample_logits(logits, masks.shape[-2:])
        loss = criterion(logits, masks)

        total_loss += loss.item()
        tracker.update(logits, masks)

    metrics = tracker.summary()
    metrics["loss"] = total_loss / len(loader)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# MC DROPOUT — Inférence incertaine (FIX P4)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def mc_dropout_inference(
    model, imgs: torch.Tensor, n_samples: int = 10
) -> tuple:
    """
    FIX P4 : Active le dropout mais DÉSACTIVE explicitement BatchNorm.
    Retourne (mean_probs, uncertainty) de shape (B, C, H, W).
    """
    all_probs = []

    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()          # Dropout actif
        if isinstance(module, nn.BatchNorm2d):
            module.eval()           # BatchNorm gelé ← FIX P4

    for _ in range(n_samples):
        outputs = model(pixel_values=imgs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.unsqueeze(0))

    all_probs = torch.cat(all_probs, dim=0)
    mean_probs = all_probs.mean(dim=0)
    uncertainty = all_probs.var(dim=0)

    model.eval()
    return mean_probs, uncertainty


# ─────────────────────────────────────────────────────────────────────────────
# TEMPERATURE SCALING — Calibration post-hoc
# ─────────────────────────────────────────────────────────────────────────────
class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, pixel_values):
        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
            logits = outputs.logits
        return logits / self.temperature

    def calibrate(self, val_loader, device, logger):
        logger.info("Calibration Temperature Scaling...")
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS(
            [self.temperature], lr=0.01, max_iter=50
        )

        all_logits, all_labels = [], []
        self.model.eval()
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device)
                out = self.model(pixel_values=imgs)
                log = upsample_logits(out.logits, masks.shape[-2:])
                all_logits.append(log.cpu())
                all_labels.append(masks.cpu())

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        def eval_fn():
            optimizer.zero_grad()
            scaled = all_logits.to(device) / self.temperature
            loss = nll_criterion(
                scaled.view(-1, scaled.shape[1]),
                all_labels.to(device).view(-1)
            )
            loss.backward()
            return loss

        optimizer.step(eval_fn)
        logger.info(f"Temperature optimale : {self.temperature.item():.4f}")
        return self.temperature.item()


# ─────────────────────────────────────────────────────────────────────────────
# CALCUL ECE
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def compute_ece(model, val_loader, device, n_bins: int = 15) -> float:
    model.eval()
    all_conf, all_acc = [], []

    for imgs, masks in val_loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        out = model(pixel_values=imgs)
        logits = upsample_logits(out.logits, masks.shape[-2:])
        probs = torch.softmax(logits, dim=1)

        conf, preds = probs.max(dim=1)
        correct = (preds == masks).float()

        all_conf.append(conf.view(-1).cpu())
        all_acc.append(correct.view(-1).cpu())

    all_conf = torch.cat(all_conf)
    all_acc = torch.cat(all_acc)

    ece = 0.0
    n = len(all_conf)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (all_conf >= lo) & (all_conf < hi)
        if mask.sum() == 0:
            continue
        acc_bin = all_acc[mask].mean().item()
        conf_bin = all_conf[mask].mean().item()
        ece += (mask.sum().item() / n) * abs(acc_bin - conf_bin)

    return ece


# ─────────────────────────────────────────────────────────────────────────────
# SAUVEGARDE
# ─────────────────────────────────────────────────────────────────────────────
def save_checkpoint(
    model, optimizer, scheduler, epoch, metrics,
    output_dir: str, tag: str = "last"
):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"segformer_landslide_{tag}.pth")
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metrics": metrics,
    }, path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    cfg = get_config()
    logger = setup_logging(cfg.output_dir)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device : {device}")
    if device.type == "cuda":
        logger.info(f"GPU    : {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_ds = Landslide4SenseDataset(
        data_root=cfg.data_root,
        split="train",
        n_channels=cfg.n_channels,
        transform=get_transforms("train", cfg.patch_size),
        modality_dropout_prob=cfg.modality_dropout_prob,
        optical_channel_indices=cfg.optical_channel_indices,
        train_ratio=cfg.train_ratio,
        seed=cfg.seed,
    )
    
    val_ds = Landslide4SenseDataset(
        data_root=cfg.data_root,
        split="val",
        n_channels=cfg.n_channels,
        transform=get_transforms("val", cfg.patch_size),
        train_ratio=cfg.train_ratio,
        seed=cfg.seed,
    )

    # Vérification rapide
    sample_img, sample_mask = train_ds[0]
    logger.info(f"Sample image shape: {sample_img.shape}")
    logger.info(f"Sample mask shape: {sample_mask.shape}")
    logger.info(f"Mask unique values: {torch.unique(sample_mask)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
    )

    # ── Modèle ───────────────────────────────────────────────────────────────
    logger.info(f"Construction SegFormer-B2 — {cfg.n_channels} canaux")
    model = build_model(cfg.n_channels, cfg.num_labels, pretrained=True)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Paramètres totaux    : {total_params:,}")
    logger.info(f"Paramètres entraîn.  : {trainable_params:,}")

    # ── Optimiseur avec LR différencié ───────────────────────────────────────
    # FIX P3 : UNE SEULE définition de l'optimizer
    encoder_params = list(model.segformer.parameters())
    decoder_params = list(model.decode_head.parameters())

    optimizer = AdamW([
        {"params": encoder_params, "lr": cfg.lr_backbone},
        {"params": decoder_params, "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)

    # ── Scheduler ────────────────────────────────────────────────────────────
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=cfg.scheduler_T0,
        T_mult=cfg.scheduler_T_mult,
        eta_min=1e-7,
    )

    # ── Perte ────────────────────────────────────────────────────────────────
    criterion = CombinedLoss(
        dice_w=cfg.dice_weight,
        focal_w=cfg.focal_weight,
        focal_gamma=cfg.focal_gamma,
        focal_alpha=cfg.focal_alpha,
    )

    # ── AMP Scaler ───────────────────────────────────────────────────────────
    scaler = GradScaler() if cfg.use_amp and device.type == "cuda" else None

    # ── Boucle d'entraînement ────────────────────────────────────────────────
    best_iou = 0.0
    no_improve_cnt = 0
    history = []

    logger.info("=" * 70)
    logger.info("DÉBUT DE L'ENTRAÎNEMENT")
    logger.info("=" * 70)

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion,
            scaler, device, logger, epoch
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # FIX P2 : scheduler.step() appelé UNE SEULE FOIS par epoch
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:03d}/{cfg.epochs} ({elapsed:.0f}s) | "
            f"Train Loss={train_metrics['loss']:.4f} IoU={train_metrics['IoU']:.4f} | "
            f"Val Loss={val_metrics['loss']:.4f} IoU={val_metrics['IoU']:.4f} "
            f"F1={val_metrics['F1']:.4f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        })

        # Sauvegarde du meilleur modèle
        val_iou = val_metrics["IoU"]
        if val_iou > best_iou:
            best_iou = val_iou
            path = save_checkpoint(
                model, optimizer, scheduler, epoch,
                val_metrics, cfg.output_dir, tag="best"
            )
            logger.info(f"  ✓ Nouveau meilleur IoU = {best_iou:.4f} — sauvegardé : {path}")
            no_improve_cnt = 0
        else:
            no_improve_cnt += 1

        # Sauvegarde périodique
        if epoch % cfg.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                val_metrics, cfg.output_dir, tag=f"epoch_{epoch:03d}"
            )

        # Early stopping
        if no_improve_cnt >= cfg.early_stop_patience:
            logger.info(
                f"Early stopping déclenché après {cfg.early_stop_patience} "
                f"epochs sans amélioration."
            )
            break

    logger.info(f"\nMeilleur Val IoU : {best_iou:.4f}")

    # ── Calibration Temperature Scaling ──────────────────────────────────────
    logger.info("\nCalibration du modèle final...")
    best_ckpt = os.path.join(cfg.output_dir, "segformer_landslide_best.pth")
    if os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])

        ts_model = TemperatureScaler(model).to(device)
        T_opt = ts_model.calibrate(val_loader, device, logger)

        ece = compute_ece(model, val_loader, device)
        logger.info(f"ECE avant calibration : {ece:.4f}")

        # Sauvegarde finale avec température
        final_path = os.path.join(cfg.output_dir, "segformer_landslide_calibrated.pth")
        torch.save({
            "model": model.state_dict(),
            "temperature": T_opt,
            "best_iou": best_iou,
            "ece": ece,
            "n_channels": cfg.n_channels,
            "history": history,
        }, final_path)
        logger.info(f"Modèle calibré sauvegardé : {final_path}")

    # ── Résumé final ─────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("RÉSUMÉ FINAL")
    logger.info("=" * 70)
    logger.info(f"Architecture    : SegFormer-B2, {cfg.n_channels} canaux")
    logger.info(f"Meilleur Val IoU: {best_iou:.4f}")
    logger.info(f"Modality Dropout: {cfg.modality_dropout_prob * 100:.0f}%")
    logger.info(f"Checkpoints     : {cfg.output_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()