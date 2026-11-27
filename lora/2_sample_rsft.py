"""
Echantillonnage par rejet : K resumes par contexte d'entrainement avec le modele de BASE (fp16, comme deploye),
on ne garde que ceux qui passent tous les controles. Le LoRA apprend donc a produire des resumes fideles, sans modele
enseignant externe ni gabarit.
  python 2_sample_rsft.py --k 8 --max_ctx 500      (--smoke pour 3 contextes)
"""
import argparse, json, random
from lora_common import *
p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=8); p.add_argument("--max_ctx", type=int, default=500)
p.add_argument("--per_ctx", type=int, default=2); p.add_argument("--smoke", action="store_true"); p.add_argument("--no_fewshot", action="store_true")
p.add_argument("--inp", default="lora_data/contexts.json"); p.add_argument("--out", default="lora_data/rsft_train.json")
a = p.parse_args()
ctxs = [c for c in json.load(open(a.inp)) if c["split"] == "train"][: (3 if a.smoke else a.max_ctx)]
m, proc = load_base(); m.eval()
rng = random.Random(0); keep = []; tried = ok_ctx = 0
for i, c in enumerate(ctxs):
    outs = generate(m, proc, load_image(c["image"]), c["facts"], n=a.k, sample=True, fewshot=not a.no_fewshot)
    good = list(dict.fromkeys(o for o in outs if check(o, c)["good"]))
    tried += len(outs); ok_ctx += bool(good)
    for o in rng.sample(good, min(a.per_ctx, len(good))):
        keep.append(dict(facts=c["facts"], image=c["image"], target=o))
    print(f"{i+1}/{len(ctxs)} bons {len(good)}/{len(outs)}  total garde {len(keep)}", flush=True)
print(f"contextes avec au moins un bon resume : {ok_ctx}/{len(ctxs)} ; taux d'echantillons bons : {sum(1 for _ in keep)/max(tried,1):.3f}")
json.dump(keep, open(a.out, "w"), indent=1, ensure_ascii=False)