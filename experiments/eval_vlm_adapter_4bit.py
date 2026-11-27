"""VARIANTE 4 BITS (configuration de l'application : base quantifiee 4 bits). Memes 30 contextes (graine 123) que la version fp16.
Evalue l'adaptateur LoRA de Qwen2-VL sur 30 contextes jamais vus a l'entrainement
(10 crue, 10 glissement, 10 combine), avec et sans adaptateur.
Mesure : JSON valide, champs d'entrainement presents, type d'evenement coherent avec le contexte.
Lancer depuis la racine :  python eval_vlm_adapter_4bit.py
Sortie : outputs/eval_vlm_adapter_4bit.json
"""
import json, random, re, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

BASE, LORA = "Qwen/Qwen2-VL-2B-Instruct", "src/models/qwen_mhia_lora"
KEYS = ["event_type", "severity", "confidence", "affected_area_km2", "priority_zones",
        "key_findings", "recommended_actions", "confidence_score"]
EXPECTED = {"flood": {"flood", "flash_flood"}, "landslide": {"landslide"}, "compound": {"compound", "compound_hazard", "compound_flood_landslide"}}
LOCS = ["Wilaya de Souk Ahras, Algerie", "Wilaya d'Annaba, Algerie", "Wilaya de Bejaia, Algerie", "Wilaya de Tizi Ouzou, Algerie"]
ZONES = ["nord_ouest_cote", "nord_est_cote", "sud_ouest_tell_atlas", "sud_est_tell_atlas"]

random.seed(123)
cases = []
for kind in ["flood", "landslide", "compound"]:
    for _ in range(10):
        fl = random.randint(2000, 120000) if kind in ("flood", "compound") else 0
        ls = random.randint(500, 30000) if kind in ("landslide", "compound") else 0
        cases.append(dict(kind=kind, loc=random.choice(LOCS), zone=random.choice(ZONES), fl=fl, ls=ls,
                          pct=round((fl + ls) / 159000 * 100, 3)))

def prompt(c):
    lines = ["Analyze this satellite image for hazard assessment.", f"Location: {c['loc']}"]
    if c["fl"]: lines.append(f"Flood pixels: {c['fl']:,}")
    if c["ls"]: lines.append(f"Landslide pixels: {c['ls']:,}")
    lines += [f"Coverage: {c['pct']:.3f}%", f"Most affected: {c['zone']}", "Respond ONLY with valid JSON."]
    return "\n".join(lines)

processor = AutoProcessor.from_pretrained(BASE)
from transformers import BitsAndBytesConfig
model = Qwen2VLForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
model = PeftModel.from_pretrained(model, LORA)
# --- chargement robuste : les cles de l'adaptateur (entraine avec une autre version de transformers) ne correspondent pas
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
raw_sd = load_file(LORA + "/adapter_model.safetensors")
fixed = {}
for k, v in raw_sd.items():
    m = re.search(r"layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_([AB])\.weight", k)
    if m:
        fixed[f"base_model.model.model.layers.{m.group(1)}.self_attn.{m.group(2)}_proj.lora_{m.group(3)}.weight"] = v
print("cles de l'adaptateur reconnues :", len(fixed), "/", len(raw_sd), "| exemple de cle d'origine :", next(iter(raw_sd)))
set_peft_model_state_dict(model, fixed)
nb = [p.float().norm().item() for n, p in model.named_parameters() if "lora_B" in n]
print("matrices lora_B dans le modele :", len(nb), "| norme mediane :", sorted(nb)[len(nb)//2] if nb else None)
assert nb and max(nb) > 0, "ADAPTATEUR TOUJOURS NON CHARGE (lora_B nul)"
model.eval()
img = Image.new("RGB", (224, 224), (90, 110, 130))

def generate(c):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt(c)}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[text], images=[img], return_tensors="pt").to(model.device, torch.float16)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=400, do_sample=False)
    return processor.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

def score(raw, kind):
    t = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        d = json.loads(t); valid = True
    except Exception:
        d, valid = None, False
    has = valid and isinstance(d, dict) and all(k in d for k in KEYS)
    typ = valid and isinstance(d, dict) and d.get("event_type") in EXPECTED[kind]
    return valid, has, typ

res = {}
for mode in ["adapter", "base"]:
    rows = []
    for c in cases:
        if mode == "adapter": raw = generate(c)
        else:
            with model.disable_adapter(): raw = generate(c)
        v, h, t = score(raw, c["kind"])
        low = raw.lower()
        rows.append(dict(kind=c["kind"], valid=v, all_keys=h, type_ok=t,
                         has_cjk=bool(re.search(r"[\u4e00-\u9fff]", raw)),
                         mentions_landslide=("landslide" in low),
                         invented_prob=("max prob" in low or "max. prob" in low),
                         severity=(json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()).get("severity") if v else None),
                         cov_gt100=(c["pct"] > 100), raw=raw))
    res[mode] = rows
    print(f"\n== {mode} ==")
    for x in rows[:1] + rows[10:11] + rows[20:21]: print("  exemple", x["kind"], "->", x["raw"][:350].replace("\n", " "))
    for kind in ["flood", "landslide", "compound", "all"]:
        r = [x for x in rows if kind == "all" or x["kind"] == kind]
        n = len(r)
        print(f"   caracteres chinois {sum(x['has_cjk'] for x in r)}/{n} | cite 'landslide' {sum(x['mentions_landslide'] for x in r)}/{n} | probabilite max inventee {sum(x['invented_prob'] for x in r)}/{n} | severite 'high' {sum(x['severity']=='high' for x in r)}/{n}")
        print(f"{kind:10s} JSON valide {sum(x['valid'] for x in r)}/{n} | 8 champs {sum(x['all_keys'] for x in r)}/{n} | type correct {sum(x['type_ok'] for x in r)}/{n}")
json.dump(res, open("outputs/eval_vlm_adapter_4bit.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("-> outputs/eval_vlm_adapter_4bit.json")
