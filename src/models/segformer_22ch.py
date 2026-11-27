import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

def build_segformer_22ch():
    # Charger poids pré-entraînés
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b2-finetuned-ade-512-512",
        num_labels=2,
        id2label={0: "no_flood", 1: "flood"},
        label2id={"no_flood": 0, "flood": 1},
        ignore_mismatched_sizes=True,
    )

    # Trouver la conv d'entrée (3 canaux RGB)
    patch_emb = model.segformer.encoder.patch_embeddings[0]
    old_proj   = None
    old_name   = None
    for name, module in patch_emb.named_modules():
        if isinstance(module, nn.Conv2d) and module.in_channels == 3:
            old_proj = module
            old_name = name
            break

    # Remplacer par conv 22 canaux
    new_proj = nn.Conv2d(
        22, old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        bias=old_proj.bias is not None,
    )

    # Initialisation intelligente :
    # canaux RGB (0,1,2) → copier depuis pré-entraîné
    # canaux restants (3-21) → initialiser avec moyenne des poids RGB
    with torch.no_grad():
        # Copier les 3 premiers canaux (VV≈R, VH≈G, ratio≈B)
        new_proj.weight[:, :3, :, :] = old_proj.weight[:, :3, :, :]
        # Initialiser les 19 canaux restants avec la moyenne RGB
        mean_rgb = old_proj.weight.mean(dim=1, keepdim=True)
        for c in range(3, 22):
            new_proj.weight[:, c:c+1, :, :] = mean_rgb
        if old_proj.bias is not None:
            new_proj.bias[:] = old_proj.bias[:]

    setattr(patch_emb, old_name, new_proj)
    return model


# class DiceFocalLoss(nn.Module):
#     def __init__(self, alpha=0.5, gamma=2.0):
#         super().__init__()
#         self.alpha = alpha
#         self.gamma = gamma

#     def dice_loss(self, pred, target):
#         pred   = torch.softmax(pred, dim=1)[:, 1]
#         target = target.float()
#         intersection = (pred * target).sum()
#         smooth = 10.0   # était 1.0 — smooth plus grand = moins agressif sur les FP
#         return 1 - (2*intersection + smooth) / (pred.sum() + target.sum() + smooth)



#     def focal_loss(self, pred, target):
#         ce = F.cross_entropy(pred, target, reduction='none')
#         pt = torch.exp(-ce)
#         return ((1 - pt) ** self.gamma * ce).mean()


#     # def focal_loss(self, pred, target):
#     # # pos_weight=50 pour compenser ratio 1.28% pixels landslide
#     #        weight = torch.tensor([1.0, 50.0], device=pred.device)
#     #        ce = F.cross_entropy(pred, target, weight=weight, reduction='none')
#     #        pt = torch.exp(-ce)
#     #        return ((1 - pt) ** self.gamma * ce).mean()

#     # def focal_loss(self, pred, target):
#     #      # pos_weight calculé dynamiquement depuis le batch
#     #      n_neg = (target == 0).sum().float()
#     #      n_pos = (target == 1).sum().float()
#     #      pw = torch.clamp(n_neg / (n_pos + 1e-6), min=1.0, max=20.0)
#     #      weight = torch.tensor([1.0, pw.item()], device=pred.device)
#     #      ce = F.cross_entropy(pred, target, weight=weight, reduction='none')
#     #      pt = torch.exp(-ce)
#     #      return ((1 - pt) ** self.gamma * ce).mean()

    

#     def forward(self, pred, target):
#         if pred.shape[-1] != target.shape[-1]:
#             pred = F.interpolate(pred, size=target.shape[-2:],
#                                  mode='bilinear', align_corners=False)
#         return self.alpha * self.dice_loss(pred, target) + \
#                (1 - self.alpha) * self.focal_loss(pred, target)


class DiceFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def dice_loss(self, pred, target):
        pred   = torch.softmax(pred, dim=1)[:, 1]
        target = target.float()
        intersection = (pred * target).sum()
        smooth = 1.0
        return 1 - (2*intersection + smooth) / (pred.sum() + target.sum() + smooth)

    def focal_loss(self, pred, target):
        # pos_weight fixe = 10 — stable, pas dynamique par batch
        weight = torch.tensor([1.0, 10.0], device=pred.device)
        ce = F.cross_entropy(pred, target, weight=weight, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def forward(self, pred, target):
        if pred.shape[-1] != target.shape[-1]:
            pred = F.interpolate(pred, size=target.shape[-2:],
                                 mode='bilinear', align_corners=False)
        return self.alpha * self.dice_loss(pred, target) + \
               (1 - self.alpha) * self.focal_loss(pred, target)

if __name__ == "__main__":
    import torch
    model = build_segformer_22ch().cuda()

    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parametres : {total:.1f}M")

    # Smoke test
    dummy = torch.randn(2, 22, 512, 512).cuda()
    out   = model(pixel_values=dummy)
    print(f"Forward OK : {out.logits.shape}")
    print(f"VRAM       : {torch.cuda.memory_allocated()/1e9:.2f} GB")
    del dummy