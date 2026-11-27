"""Temps de generation du rapport (Qwen2-VL-2B + LoRA, fp16). Depuis la racine :  python timing_vlm.py
3 contextes (crue, glissement, combine), 1 generation d'echauffement, puis 5 mesures par contexte. Image 448x448 (256 jetons visuels).
Sortie : outputs/results/timing_vlm.json"""
import sys, os, json, time, torch
sys.path.insert(0, ".")
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from src.models.lora_utils import load_lora_fixed

BASE, LORA = "Qwen/Qwen2-VL-2B-Instruct", "src/models/qwen_mhia_lora"
t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(BASE)
Q4 = len(sys.argv) > 1 and sys.argv[1] == "4bit"      # configuration de l'application (loaders.py) : base quantifiee 4 bits
kw = {}
if Q4:
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
print("mode :", "4 bits (application)" if Q4 else "fp16")
base = Qwen2VLForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto", **kw)
model = load_lora_fixed(base, LORA); torch.cuda.synchronize(); load_s = time.perf_counter() - t0
print("chargement (modele + adaptateur) : %.1f s" % load_s)
img = Image.new("RGB", (448, 448), (90, 110, 130))
CTX = {"flood": (80000, 0, "nord_est_cote"), "landslide": (0, 12000, "sud_est_tell_atlas"), "compound": (60000, 9000, "nord_ouest_cote")}

def prompt(fl, ls, zone):
    lines = ["Analyze this satellite image for hazard assessment.", "Location: Wilaya de Souk Ahras, Algerie"]
    if fl: lines.append(f"Flood pixels: {fl:,}")
    if ls: lines.append(f"Landslide pixels: {ls:,}")
    lines += [f"Coverage: {(fl + ls) / 159000 * 100:.3f}%", f"Most affected: {zone}", "Respond ONLY with valid JSON."]
    return "\n".join(lines)

def gen(c):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt(*c)}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[text], images=[img], return_tensors="pt").to(model.device, torch.float16)
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.no_grad(): out = model.generate(**inp, max_new_tokens=400, do_sample=False)
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    return dt, out.shape[1] - inp["input_ids"].shape[1], inp["input_ids"].shape[1]

gen(CTX["flood"])                                   # echauffement
rows = []
for k, c in CTX.items():
    for _ in range(5):
        dt, nt, ni = gen(c); rows.append(dict(ctx=k, s=round(dt, 2), new_tokens=nt, prompt_tokens=ni))
import numpy as np
res = dict(mode="4bit" if Q4 else "fp16", gpu=torch.cuda.get_device_name(0), load_s=round(load_s, 1), n=len(rows),
           median_s=round(float(np.median([r["s"] for r in rows])), 1), min_s=min(r["s"] for r in rows), max_s=max(r["s"] for r in rows),
           median_new_tokens=int(np.median([r["new_tokens"] for r in rows])), median_prompt_tokens=int(np.median([r["prompt_tokens"] for r in rows])),
           tokens_per_s=round(float(np.median([r["new_tokens"] / r["s"] for r in rows])), 1),
           peak_gpu_mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2), rows=rows)
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
os.makedirs("outputs/results", exist_ok=True); json.dump(res, open(f"outputs/results/timing_vlm_{'4bit' if Q4 else 'fp16'}.json", "w"), indent=2)