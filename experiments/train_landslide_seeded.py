"""
Entrainement Landslide4Sense avec graine, memes donnees/split/perte que train_landslide_v3_adainit.py.
  --arch segformer|unet   --input 22|14   --dropout 0.3|0.0   --seed N
  22 : data/l4s_patches/l4s_patches_v3.npy   14 : data/l4s_patches/l4s_patches_14ch.npy (rebuild_l4s_14ch.py)
Split : --split fixed (defaut) ou official (3794/245/800). Split FIXE (graine 42, 3387/725/727) ; seul l'entrainement (init de la tete, echantillonnage, augmentation) depend de --seed.
Metriques de test : IoU/F1/precision/rappel POOLES sur tous les pixels (comme l'article), a 0.5 et a 0.35.
Lancer depuis la racine :  python train_landslide_seeded.py --arch segformer --input 22 --dropout 0.3 --seed 0
"""
import sys, os, json, time, random, argparse
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="segformer"); ap.add_argument("--input", type=int, default=22)
ap.add_argument("--dropout", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--split", default="fixed", choices=["fixed","official"])
ap.add_argument("--base", type=int, default=64); ap.add_argument("--epochs", type=int, default=80)
A = ap.parse_args()
assert A.input in (22, 14) and A.arch in ("segformer", "unet")
if A.input == 14: assert A.dropout == 0.0, "pas de modality dropout pour le 14 canaux natif"
TAG = f"{A.arch}{A.input}_d{int(A.dropout*100)}" + ("_off" if A.split == "official" else "")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed); torch.cuda.manual_seed_all(A.seed)

CFG = dict(batch_size=8, epochs=A.epochs, lr_backbone=6e-6, lr_head=6e-5, lr_unet=1e-3, weight_decay=0.01, patience=20,
           pos_weight_sampler=5, focal_pos_weight=10.0, opt_ch=list(range(5, 18)))
D = "data/l4s_patches"
pfile = "l4s_patches_v3.npy" if A.input == 22 else "l4s_patches_14ch.npy"
P = np.load(f"{D}/{pfile}", mmap_mode="r"); M = np.load(f"{D}/l4s_masks_v3.npy", mmap_mode="r")
n = len(P); assert len(M) == n
if A.split == "official":
    # ordre de reconstruction : train -> validation -> test (officiels L4S, 5 patches vides exclus du train)
    assert n == 4839, n
    ar = np.arange(n); itr, iva, ite = ar[:3794], ar[3794:3794 + 245], ar[3794 + 245:]
else:
    idx = np.random.RandomState(42).permutation(n)        # identique a np.random.seed(42); permutation(n)
    ntr, nva = int(0.70 * n), int(0.15 * n)
    itr, iva, ite = idx[:ntr], idx[ntr:ntr + nva], idx[ntr + nva:]
print(TAG, "seed", A.seed, "| train/val/test", len(itr), len(iva), len(ite))


class DS(Dataset):
    def __init__(self, ii, aug, drop):
        self.X, self.Y, self.aug, self.drop = P[ii], M[ii], aug, drop
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = torch.from_numpy(np.asarray(self.X[i], dtype=np.float32).copy()); y = torch.from_numpy(self.Y[i].astype(np.int64))
        if self.aug:
            if torch.rand(1) > .5: x, y = torch.flip(x, [-1]), torch.flip(y, [-1])
            if torch.rand(1) > .5: x, y = torch.flip(x, [-2]), torch.flip(y, [-2])
            if torch.rand(1) > .5:
                k = torch.randint(1, 4, (1,)).item(); x, y = torch.rot90(x, k, [-2, -1]), torch.rot90(y, k, [-2, -1])
        if self.drop > 0 and torch.rand(1).item() < self.drop:
            x[CFG["opt_ch"]] = 0.0
        return x, y


tr, va, te = DS(itr, True, A.dropout), DS(iva, False, 0), DS(ite, False, 0)
has_pos = (tr.Y.reshape(len(tr.Y), -1).max(1) > 0)
w = np.where(has_pos, CFG["pos_weight_sampler"], 1.0)
sampler = WeightedRandomSampler(torch.from_numpy(w).float(), len(w), replacement=True)
LT = DataLoader(tr, batch_size=CFG["batch_size"], sampler=sampler, num_workers=0)
LV = DataLoader(va, batch_size=CFG["batch_size"], shuffle=False, num_workers=0)
LE = DataLoader(te, batch_size=CFG["batch_size"], shuffle=False, num_workers=0)


def build_segformer(in_ch):
    from transformers import SegformerForSemanticSegmentation
    m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512", num_labels=2,
        id2label={0: "no", 1: "yes"}, label2id={"no": 0, "yes": 1}, ignore_mismatched_sizes=True)
    pe = m.segformer.encoder.patch_embeddings[0]
    for name, mod in pe.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            old, oname = mod, name; break
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = old.weight[:, :3]
        mean = old.weight.mean(1, keepdim=True)
        for c in range(3, in_ch): new.weight[:, c:c + 1] = mean
        if old.bias is not None: new.bias[:] = old.bias
    setattr(pe, oname, new)
    return m


class DiceFocal(nn.Module):
    def __init__(s, alpha=.6, gamma=2., pw=10.): super().__init__(); s.a, s.g, s.pw = alpha, gamma, pw
    def forward(s, pred, tgt):
        if pred.shape[-1] != tgt.shape[-1]: pred = F.interpolate(pred, size=tgt.shape[-2:], mode="bilinear", align_corners=False)
        p = pred.softmax(1)[:, 1]; t = tgt.float()
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        ce = F.cross_entropy(pred, tgt, weight=torch.tensor([1., s.pw], device=pred.device), reduction="none")
        pt = torch.exp(-ce); focal = ((1 - pt) ** s.g * ce).mean()
        return s.a * dice + (1 - s.a) * focal


if A.arch == "segformer":
    model = build_segformer(A.input).to(DEV)
    opt = AdamW([{"params": list(model.segformer.parameters()), "lr": CFG["lr_backbone"], "weight_decay": CFG["weight_decay"]},
                 {"params": list(model.decode_head.parameters()), "lr": CFG["lr_head"], "weight_decay": 1e-4}])
else:
    from src.models.mhia_unet import UNet
    model = UNet(A.input, 2, A.base).to(DEV)
    opt = AdamW(model.parameters(), lr=CFG["lr_unet"], weight_decay=1e-4)
nparams = sum(p.numel() for p in model.parameters()) / 1e6
print("parametres : %.1f M" % nparams)
crit = DiceFocal(pw=CFG["focal_pos_weight"])
sched = ReduceLROnPlateau(opt, mode="max", factor=.5, patience=8, min_lr=1e-7)


def up(lg): return F.interpolate(lg, size=(128, 128), mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(loader, thr=None, pooled=False):
    model.eval(); ious = []; tp = fp = fn = 0
    for x, y in loader:
        x, y = x.to(DEV), y.to(DEV)
        pr = up(model(pixel_values=x).logits)
        p = (pr.softmax(1)[:, 1] > thr) if thr is not None else pr.argmax(1) == 1
        t = (p & (y == 1)).sum().item(); f = (p & (y == 0)).sum().item(); g = ((~p) & (y == 1)).sum().item()
        tp += t; fp += f; fn += g; ious.append(t / (t + f + g + 1e-6))
    r = dict(iou=tp / (tp + fp + fn + 1e-9), f1=2 * tp / (2 * tp + fp + fn + 1e-9), precision=tp / (tp + fp + 1e-9), recall=tp / (tp + fn + 1e-9))
    return (float(np.mean(ious)), r)


os.makedirs("outputs/results", exist_ok=True)
ck = f"outputs/ckpt_landslide_{TAG}_s{A.seed}.pt"
best, bad, best_ep, times = -1, 0, 0, []
T0 = time.time()
for ep in range(1, CFG["epochs"] + 1):
    t0 = time.time(); model.train(); ls = []
    for x, y in LT:
        x, y = x.to(DEV), y.to(DEV)
        opt.zero_grad(); loss = crit(model(pixel_values=x).logits, y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); ls.append(loss.item())
    vm, _ = evaluate(LV); sched.step(vm); times.append(time.time() - t0)
    flag = ""
    if vm > best:
        best, bad, best_ep = vm, 0, ep; flag = " *** BEST"
        torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "val_iou": vm, "args": vars(A)}, ck)
    else:
        bad += 1
    print(f"ep {ep:2d} | loss {np.mean(ls):.4f} | val IoU(batch-mean) {vm:.4f} | {times[-1]:.0f}s{flag}", flush=True)
    if bad >= CFG["patience"]: print("early stopping"); break

model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model_state_dict"])
_, t50 = evaluate(LE); _, t35 = evaluate(LE, thr=0.35); bm, _ = evaluate(LE)
out = dict(tag=TAG, seed=A.seed, arch=A.arch, input_channels=A.input, modality_dropout=A.dropout, params_M=round(nparams, 2),
           best_epoch=best_ep, best_val_iou_batchmean=round(best, 4), test_batchmean_iou=round(bm, 4),
           test_pooled_thr0_5={k: round(v, 4) for k, v in t50.items()}, test_pooled_thr0_35={k: round(v, 4) for k, v in t35.items()},
           mean_epoch_s=round(float(np.mean(times)), 1), total_min=round((time.time() - T0) / 60, 1),
           split=("official L4S 3794/245/800" if A.split == "official" else "fixed seed 42 (3387/725/727)"))
json.dump(out, open(f"outputs/results/landslide_seeded_{TAG}_s{A.seed}.json", "w"), indent=2)
print(json.dumps(out, indent=2))
