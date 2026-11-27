"""
U-Net (memes entrees 22 canaux, meme recette de modality dropout, meme perte et memes donnees que
train_flood_dropout_fixedmask.py). Lancer : python train_flood_unet.py 0
"""
import sys, os, json, time, random
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.mhia_unet import UNet

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
BASE = int(sys.argv[2]) if len(sys.argv) > 2 else 32
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
CFG = dict(batch_size=4, epochs=60, lr=3e-4, weight_decay=1e-4, patience=12, mixed_precision=True,
           modality_dropout_p=0.30, optical_channels=list(range(3, 20)), seed=SEED, base=BASE)
tr = DataLoader(Sen1Floods11FullDataset("train"), batch_size=4, shuffle=True, num_workers=0)
va = DataLoader(Sen1Floods11FullDataset("val"), batch_size=4, shuffle=False, num_workers=0)
te = DataLoader(Sen1Floods11FullDataset("test"), batch_size=4, shuffle=False, num_workers=0)
model = UNet(22, 2, BASE).cuda()
nparams = sum(p.numel() for p in model.parameters()) / 1e6; print("parametres : %.1f M" % nparams)


class DiceFocal(torch.nn.Module):
    def forward(s, pred, tgt):
        p = pred.softmax(1)[:, 1]; t = tgt.float()
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        ce = F.cross_entropy(pred, tgt, weight=torch.tensor([1., 10.], device=pred.device), reduction="none")
        pt = torch.exp(-ce); return .5 * dice + .5 * ((1 - pt) ** 2 * ce).mean()


crit = DiceFocal(); opt = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
sched = CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=1e-7); scaler = torch.cuda.amp.GradScaler(enabled=True)
OPT = CFG["optical_channels"]


def iou_of(lg, y):
    pr = lg.argmax(1); tp = ((pr == 1) & (y == 1)).sum().float(); fp = ((pr == 1) & (y == 0)).sum().float(); fn = ((pr == 0) & (y == 1)).sum().float()
    return (tp / (tp + fp + fn + 1e-6)).item()


def evaluate(loader, mask):
    tp = fp = fn = 0; model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            for c in mask: x[:, c] = 0.0
            p = model(pixel_values=x).logits.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    return tp / (tp + fp + fn + 1e-9), 2 * tp / (2 * tp + fp + fn + 1e-9), tp / (tp + fp + 1e-9), tp / (tp + fn + 1e-9)


os.makedirs("outputs/results", exist_ok=True)
ck = f"outputs/best_unet_flood_b{BASE}_s{SEED}.pt"; best, wait, hist, T0 = 0.0, 0, [], time.time()
for ep in range(1, CFG["epochs"] + 1):
    t0 = time.time(); model.train(); ls = []
    for x, y in tr:
        x, y = x.cuda(), y.cuda()
        if torch.rand(1).item() < CFG["modality_dropout_p"]:
            for c in OPT: x[:, c] = 0.0
        opt.zero_grad()
        with torch.cuda.amp.autocast():
            loss = crit(model(pixel_values=x).logits.float(), y)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); ls.append(loss.item())
    model.eval(); vf, vs = [], []
    with torch.no_grad():
        for x, y in va:
            x, y = x.cuda(), y.cuda(); vf.append(iou_of(model(pixel_values=x).logits, y))
            for c in OPT: x[:, c] = 0.0
            vs.append(iou_of(model(pixel_values=x).logits, y))
    sched.step(); vi, vsr = float(np.mean(vf)), float(np.mean(vs))
    hist.append(dict(epoch=ep, train_loss=float(np.mean(ls)), val_iou_full=vi, val_iou_sar_only=vsr))
    print(f"ep {ep:2d} | loss {np.mean(ls):.4f} | val IoU full {vi:.4f} | SAR-only {vsr:.4f} | {time.time()-t0:.0f}s" + (" *** BEST" if vi > best else ""), flush=True)
    if vi > best:
        best, wait = vi, 0; torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "config": CFG}, ck)
    else:
        wait += 1
        if wait >= CFG["patience"]: print("early stopping"); break
model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"])
full, sar = evaluate(te, []), evaluate(te, OPT)
names = ["iou", "f1", "precision", "recall"]
res = dict(seed=SEED, arch="UNet", base=BASE, params_M=round(nparams, 2), best_val_iou=round(best, 4),
           test_full=dict(zip(names, [round(v, 4) for v in full])), test_sar_only_all_optical_masked=dict(zip(names, [round(v, 4) for v in sar])),
           total_min=round((time.time() - T0) / 60, 1))
json.dump(res, open(f"outputs/results/results_flood_unet_b{BASE}_s{SEED}.json", "w"), indent=2); print(json.dumps(res, indent=2))
