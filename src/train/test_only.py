# test_only.py
import sys, os
sys.path.insert(0, '.')
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch

opt_ch = list(range(5, 18))

ckpt = torch.load("outputs/best_segformer_flood_dropout.pt",
                  weights_only=False)
print(f"Best epoch : {ckpt['epoch']}")
print(f"Val IoU full   : {ckpt['val_iou']:.4f}")
print(f"Val IoU sar    : {ckpt['iou_sar_only']:.4f}")
print(f"Δconf          : {ckpt['delta_conf']:+.4f}")

model = build_segformer_22ch().cuda()
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

test_ds     = Sen1Floods11FullDataset("test")
test_loader = DataLoader(test_ds, batch_size=4,
                         shuffle=False, num_workers=0)

# Mode complet
tp=fp=fn=0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(512,512),
                      mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        tp += ((preds==1)&(labels==1)).sum().item()
        fp += ((preds==1)&(labels==0)).sum().item()
        fn += ((preds==0)&(labels==1)).sum().item()

test_iou = tp/(tp+fp+fn+1e-6)
test_f1  = 2*tp/(2*tp+fp+fn+1e-6)

# Mode SAR-only
tp_s=fp_s=fn_s=0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        for c in opt_ch:
            imgs[:, c, :, :] = 0.0
        logits = model(pixel_values=imgs).logits
        logits_up = F.interpolate(logits, size=(512,512),
                      mode='bilinear', align_corners=False)
        preds = logits_up.argmax(dim=1)
        tp_s += ((preds==1)&(labels==1)).sum().item()
        fp_s += ((preds==1)&(labels==0)).sum().item()
        fn_s += ((preds==0)&(labels==1)).sum().item()

test_iou_sar = tp_s/(tp_s+fp_s+fn_s+1e-6)
test_f1_sar  = 2*tp_s/(2*tp_s+fp_s+fn_s+1e-6)

print("\n" + "="*50)
print("   RÉSULTATS TEST SET — POUR LE MÉMOIRE")
print("="*50)
print(f"   IoU  mode complet  : {test_iou:.4f}")
print(f"   F1   mode complet  : {test_f1:.4f}")
print(f"   IoU  mode SAR-only : {test_iou_sar:.4f}")
print(f"   F1   mode SAR-only : {test_f1_sar:.4f}")
print(f"   Dégradation IoU    : {test_iou-test_iou_sar:+.4f} "
      f"({(test_iou-test_iou_sar)/test_iou*100:.1f}%)")
print("="*50)