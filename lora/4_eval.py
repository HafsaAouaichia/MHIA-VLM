"""Evaluation sur les contextes de TEST (scenes jamais vues) : base fp16 vs base + adaptateur, decodage glouton comme au deploiement.
Critere d'adoption fixe a l'avance : gain du taux de resumes 'bons' >= 10 points, IC95 % du bootstrap apparie excluant 0, couverture non reduite."""
import argparse, json, numpy as np
from lora_common import *
p = argparse.ArgumentParser()
p.add_argument("--adapter", default="outputs/qwen2vl_lora_v2"); p.add_argument("--max_ctx", type=int, default=200)
p.add_argument("--inp", default="lora_data/contexts.json"); p.add_argument("--out", default="outputs/results/lora_v2_eval.json")
a = p.parse_args()
ctxs = [c for c in json.load(open(a.inp)) if c["split"] == "test"][: a.max_ctx]
m, proc = load_base(); m.eval()
def run(model, tag):
    rows = []
    for i, c in enumerate(ctxs):
        g = generate(model, proc, load_image(c["image"]), c["facts"])[0]
        rows.append(dict(check(g, c), gen=g, kind=c["kind"])); print(tag, i + 1, flush=True)
    return rows
base = run(m, "base")
from peft import PeftModel
m2 = PeftModel.from_pretrained(m, a.adapter); m2.eval()
lora = run(m2, "lora")
def agg(rows): return {k: float(np.mean([r[k] for r in rows])) for k in ("accepted", "coverage", "consistent", "sentences_ok", "verify_ok", "faithful", "good")}
gb = np.array([r["good"] for r in base], float); gl = np.array([r["good"] for r in lora], float)
rng = np.random.default_rng(0); diffs = []
for _ in range(5000):
    idx = rng.integers(0, len(gb), len(gb)); diffs.append(gl[idx].mean() - gb[idx].mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
res = dict(n=len(ctxs), base=agg(base), lora=agg(lora), good_gain=float(gl.mean() - gb.mean()), good_gain_ci95=[float(lo), float(hi)],
           by_kind={k: dict(base=float(np.mean([r["good"] for r in base if r["kind"] == k])), lora=float(np.mean([r["good"] for r in lora if r["kind"] == k]))) for k in sorted({r["kind"] for r in base})},
           adopt=bool(gl.mean() - gb.mean() >= 0.10 and lo > 0 and agg(lora)["coverage"] >= agg(base)["coverage"]))
import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(dict(summary=res, examples=[dict(base=b["gen"], lora=l["gen"]) for b, l in zip(base[:10], lora[:10])]), open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=2))
