import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import re, json, random

VLM_ID = "Qwen/Qwen2-VL-2B-Instruct"
IMG_SIZE = 512

PROMPT = ("You write a short situation summary (3 sentences, plain text, no JSON) for emergency managers. "
          "Use ONLY the facts below. Do not invent numbers, places or causes, and do not predict consequences. "
          "'Max probability' is the detector's confidence, not the chance that an event occurs. "
          "The last sentence must say that the results need confirmation by field inspection.\n\nFacts:\n")


FEWSHOT = """Here are four examples of correct summaries.

Facts:
Event type (rule-based): flash_flood
Severity (rule-based): moderate
Flood: 48,210 pixels, 4.82 km2, max probability 0.874
Flood zones: Sidi Aich, Akbou
Summary: A flash flood of moderate severity was detected over 48,210 pixels (4.82 km2), with a maximum detector probability of 0.874. The affected zones include Sidi Aich and Akbou. These results are automatic and need confirmation by field inspection.

Facts:
Event type (rule-based): landslide
Severity (rule-based): low
Landslide: 640 pixels, max probability 0.78
Landslide zones: Taher
Summary: A landslide of low severity was detected over 640 pixels, with a maximum detector probability of 0.78. The affected zone is Taher. These results are automatic and need confirmation by field inspection.

Facts:
Event type (rule-based): compound_hazard
Severity (rule-based): high
Flood: 12,300 pixels, 1.23 km2, max probability 0.91
Flood zones: not identified
Landslide: 410 pixels, max probability 0.83
Landslide zones: Azzaba
Scenario flood depth (kinematic-wave PINN, 50 mm/h, 1 h): 0.21 m
Slope-stability factor of safety (assumed soil parameters): 1.8
Summary: Both a flood (12,300 pixels, 1.23 km2) and a landslide (410 pixels) were detected, so the event is classified as a compound hazard of high severity. The scenario flood depth for 50 mm/h over 1 h is 0.21 m and the factor of safety under assumed soil parameters is 1.8; the landslide zone is Azzaba. These results are automatic and need confirmation by field inspection.

Facts:
Event type (rule-based): flash_flood
Severity (rule-based): low
No flood or landslide detected in the study window
Summary: No flood or landslide was detected in the study window, so no action is triggered. The input data should be checked before drawing any conclusion. These results are automatic and need confirmation by field inspection.

Now the real case.

"""

def build_prompt(facts, fewshot=False):
    if fewshot:
        return PROMPT.replace("\n\nFacts:\n", "\n\n") + FEWSHOT + "Facts:\n" + facts + "\nSummary:"
    return PROMPT + facts

def numbers(text):
    return set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text))

def n_sentences(t):
    return len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s])

def _negated(text, word):
    return bool(re.search(r"\b(no|not|without|nor)\b[^.]{0,40}" + word, text, re.I))

def check(gen, ctx):
    """Controles objectifs d'un resume. ctx['required'] : chaines qui doivent apparaitre ; ctx['hazards'] : aleas detectes."""
    f = ctx["facts"]
    accepted = bool(gen) and "{" not in gen and numbers(gen) <= numbers(f)
    req = ctx["required"]
    cov = 1.0 if not req else sum(1 for r in req if any(alt.lower() in gen.lower() for alt in r.split("|"))) / len(req)
    cons = True
    for hz, words in (("flood", r"flood"), ("landslide", r"landslide")):
        if hz not in ctx["hazards"] and re.search(words, gen, re.I) and not _negated(gen, words):
            cons = False
    m_sev = re.search(r"Severity \(rule-based\): (\w+)", f)
    if m_sev:
        for w in {"critical", "high", "moderate", "low"} - {m_sev.group(1)}:
            if re.search(r"\b" + w + r"\b", gen, re.I):
                cons = False
    if not ctx["hazards"] and not re.search(r"\b(no|not|nothing|none)\b", gen, re.I):
        cons = False
    sent = 2 <= n_sentences(gen) <= 4
    verify = bool(re.search(r"confirm|verif|field|inspect", gen, re.I))
    faithful = not re.search(r"expected to|will (cause|result|lead)|significant|damage|displac|casualt|evacuat|weather|occurrence|likelihood|chance|precaution|safety of|residents|monitor the|\\b(high|low|moderate|critical)[- ]probability", gen, re.I)
    good = accepted and cov >= 0.8 and cons and sent and verify and faithful
    return dict(accepted=accepted, coverage=cov, consistent=cons, sentences_ok=sent, verify_ok=verify, faithful=faithful, good=good)

def load_base(fp16=True, four_bit=False):
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.float16
    m = Qwen2VLForConditionalGeneration.from_pretrained(VLM_ID, device_map="auto", **kw)
    return m, AutoProcessor.from_pretrained(VLM_ID)

def load_image(path):
    from PIL import Image
    im = Image.open(path).convert("RGB"); im.thumbnail((IMG_SIZE, IMG_SIZE)); return im

def encode(proc, img, facts, target=None, fewshot=False):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": build_prompt(facts, fewshot)}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if target is None:
        return proc(text=[text], images=[img], return_tensors="pt")
    full = text + target + "<|im_end|>"
    inp = proc(text=[full], images=[img], return_tensors="pt")
    n_prompt = proc(text=[text], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = inp["input_ids"].clone(); labels[:, :n_prompt] = -100
    inp["labels"] = labels
    return inp

def generate(model, proc, img, facts, n=1, sample=False, max_new_tokens=160, fewshot=False):
    import torch
    inp = encode(proc, img, facts, fewshot=fewshot).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens)
    if sample:
        kw.update(do_sample=True, temperature=1.2, top_p=0.98, num_return_sequences=n)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inp, **kw)
    L = inp["input_ids"].shape[1]
    return [proc.decode(o[L:], skip_special_tokens=True).strip() for o in out]