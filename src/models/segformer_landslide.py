# segformer_landslide.py
# SegFormer-B2 adapté à 22 canaux pour Sen12Landslides
# Improvements:
# - labels landslide
# - conv d'entrée 22 canaux
# - init intelligent transfer learning
# - Dice + Weighted Focal Loss
# - smooth stabilisé
# - prêt pour train.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


# =====================================================
# MODEL
# =====================================================

def build_segformer_22ch():
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        id2label={
            0: "background",
            1: "landslide"
        },
        label2id={
            "background": 0,
            "landslide": 1
        },
        ignore_mismatched_sizes=True,
    )

    # -------------------------------------------------
    # Trouver première conv RGB
    # -------------------------------------------------
    patch_emb = model.segformer.encoder.patch_embeddings[0]

    old_proj = None
    old_name = None

    for name, module in patch_emb.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            old_proj = module
            old_name = name
            break

    if old_proj is None:
        raise RuntimeError("Conv RGB introuvable.")

    # -------------------------------------------------
    # Nouvelle conv 22 canaux
    # -------------------------------------------------
    new_proj = nn.Conv2d(
        in_channels=22,
        out_channels=old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        bias=(old_proj.bias is not None),
    )

    # -------------------------------------------------
    # Initialisation intelligente
    # -------------------------------------------------
    with torch.no_grad():

        # Copier RGB pré-entraîné vers canaux 0..2
        new_proj.weight[:, :3] = old_proj.weight[:, :3]

        # Moyenne RGB pour canaux 3..21
        mean_rgb = old_proj.weight.mean(dim=1, keepdim=True)

        for c in range(3, 22):
            new_proj.weight[:, c:c+1] = mean_rgb

        if old_proj.bias is not None:
            new_proj.bias[:] = old_proj.bias

    setattr(patch_emb, old_name, new_proj)

    return model


# =====================================================
# LOSS
# =====================================================

class DiceFocalLoss(nn.Module):
    """
    Recommandé pour pixel ratio ~1%
    Loss finale =
        alpha * Dice
        + (1-alpha) * Weighted Focal
    """

    def __init__(
        self,
        alpha=0.6,
        gamma=2.0,
        pos_weight=10.0,
        smooth=10.0
    ):
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.smooth = smooth

    # ---------------------------------------------
    # Dice Loss
    # ---------------------------------------------
    def dice_loss(self, pred, target):

        pred = torch.softmax(pred, dim=1)[:, 1]
        target = target.float()

        intersection = (pred * target).sum()

        dice = (
            2 * intersection + self.smooth
        ) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1 - dice

    # ---------------------------------------------
    # Weighted Focal Loss
    # ---------------------------------------------
    def focal_loss(self, pred, target):

        weight = torch.tensor(
            [1.0, self.pos_weight],
            device=pred.device
        )

        ce = F.cross_entropy(
            pred,
            target,
            weight=weight,
            reduction="none"
        )

        pt = torch.exp(-ce)

        focal = ((1 - pt) ** self.gamma) * ce

        return focal.mean()

    # ---------------------------------------------
    # Forward
    # ---------------------------------------------
    def forward(self, pred, target):

        # Resize logits si besoin
        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(
                pred,
                size=target.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)

        return self.alpha * dice + (1 - self.alpha) * focal


# =====================================================
# METRICS
# =====================================================

@torch.no_grad()
@torch.no_grad()
def compute_iou(pred, target, eps=1e-6):

    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(
            pred,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    pred = torch.argmax(pred, dim=1)

    inter = ((pred == 1) & (target == 1)).sum().float()
    union = ((pred == 1) | (target == 1)).sum().float()

    return ((inter + eps) / (union + eps)).item()


@torch.no_grad()
@torch.no_grad()
def compute_dice(pred, target, eps=1e-6):

    if pred.shape[-2:] != target.shape[-2:]:
        pred = F.interpolate(
            pred,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    pred = torch.argmax(pred, dim=1)

    inter = ((pred == 1) & (target == 1)).sum().float()
    total = (pred == 1).sum().float() + (target == 1).sum().float()

    return ((2 * inter + eps) / (total + eps)).item()


# =====================================================
# TEST
# =====================================================

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_segformer_22ch().to(device)
    criterion = DiceFocalLoss()

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    print("=" * 60)
    print("SegFormer-B2 Landslide")
    print("=" * 60)
    print(f"Device           : {device}")
    print(f"Total Params     : {total_params:.2f} M")
    print(f"Trainable Params : {trainable:.2f} M")

    # Dummy batch réaliste dataset
    x = torch.randn(2, 22, 128, 128).to(device)
    y = torch.randint(0, 2, (2, 128, 128)).to(device)

    out = model(pixel_values=x).logits

    loss = criterion(out, y)
    iou = compute_iou(out, y)
    dice = compute_dice(out, y)

    print(f"Output shape     : {out.shape}")
    print(f"Loss             : {loss.item():.4f}")
    print(f"IoU              : {iou:.4f}")
    print(f"Dice             : {dice:.4f}")

    if device == "cuda":
        print(f"VRAM Used        : {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("=" * 60)