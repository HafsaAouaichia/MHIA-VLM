import sys, json, os, time
sys.path.insert(0, ".")
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset_flood_full import Sen1Floods11FullDataset
from src.models.segformer_22ch import build_segformer_22ch

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OPT = list(range(3, 20))
EPOCHS, PATIENCE, BATCH = 60, 12, 4
torch.manual_seed(SEED); np.random.seed(SEED)

def zero_optical(x):
    x = x.clone(); x[:, OPT] = 0.0
    return x

def loss_fn(logits, y):
    valid = ((y == 0) | (y == 1))
    yv = y.clone(); yv[~valid] = 0
    ce_focal = F.cross_entropy(logits, yv, reduction="none")
    pt = torch.exp(-ce_focal)
    focal = (((1 - pt) ** 2) * ce_focal)[valid].mean()
    prob = logits.softmax(1)[:, 1] * valid
    tgt = (yv == 1).float() * valid
    dice = 1 - (2 * (prob * tgt).sum() + 1) / (prob.sum() + tgt.sum() + 1)
    return 0.5 * dice + 0.5 * focal

def evaluate(model, loader):
    tp = fp = fn = 0
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = zero_optical(x).cuda(), y.cuda()
            lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            p = lg.argmax(1)
            tp += ((p == 1) & (y == 1)).sum().item(); fp += ((p == 1) & (y == 0)).sum().item(); fn += ((p == 0) & (y == 1)).sum().item()
    iou = tp / (tp + fp + fn + 1e-9); f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    prec = tp / (tp + fp + 1e-9); rec = tp / (tp + fn + 1e-9)
    return dict(iou=round(iou, 4), f1=round(f1, 4), precision=round(prec, 4), recall=round(rec, 4))

train = DataLoader(Sen1Floods11FullDataset("train"), batch_size=BATCH, shuffle=True, num_workers=0)
val = DataLoader(Sen1Floods11FullDataset("val"), batch_size=BATCH, shuffle=False, num_workers=0)
test = DataLoader(Sen1Floods11FullDataset("test"), batch_size=BATCH, shuffle=False, num_workers=0)
model = build_segformer_22ch().cuda()
head = [p for n, p in model.named_parameters() if "decode_head" in n]
enc = [p for n, p in model.named_parameters() if "decode_head" not in n]
opt = torch.optim.AdamW([{"params": enc, "lr": 6e-6}, {"params": head, "lr": 6e-5}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda")
best, bad, best_ep = -1, 0, 0
os.makedirs("outputs/results", exist_ok=True)
ck = f"outputs/best_segformer_flood_sar_dedicated_s{SEED}.pt"
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0; t0 = time.time()
    for x, y in train:
        x, y = zero_optical(x).cuda(), y.cuda()
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            lg = F.interpolate(model(pixel_values=x).logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss_fn(lg.float(), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item()
    sched.step()
    v = evaluate(model, val)
    flag = ""
    if v["iou"] > best:
        best, bad, best_ep = v["iou"], 0, ep
        torch.save({"model_state_dict": model.state_dict()}, ck); flag = "*** BEST"
    else:
        bad += 1
    print(f"ep {ep:2d} | loss {tl/len(train):.4f} | val SAR-only IoU {v['iou']:.4f} | {time.time()-t0:.0f}s {flag}")
    if bad >= PATIENCE:
        print("early stopping"); break
model.load_state_dict(torch.load(ck, weights_only=False)["model_state_dict"])
out = {"seed": SEED, "best_epoch": best_ep, "best_val_iou": round(best, 4), "test_sar_only": evaluate(model, test)}
print(json.dumps(out, indent=2))
json.dump(out, open(f"outputs/results/results_flood_sar_dedicated_s{SEED}.json", "w"), indent=2)
