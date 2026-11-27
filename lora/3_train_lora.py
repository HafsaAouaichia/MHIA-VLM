"""QLoRA (4 bits, rang 8) sur les resumes retenus. Charge uniquement les couches q,k,v,o du modele de langage."""
import argparse, json, random, torch
from lora_common import *
p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=2); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--accum", type=int, default=8); p.add_argument("--inp", default="lora_data/rsft_train.json")
p.add_argument("--out", default="outputs/qwen2vl_lora_v2")
a = p.parse_args()
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
m, proc = load_base(four_bit=True)
m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
m.print_trainable_parameters()
data = json.load(open(a.inp)); random.Random(0).shuffle(data)
opt = torch.optim.AdamW([p_ for p_ in m.parameters() if p_.requires_grad], lr=a.lr)
steps = a.epochs * len(data); step = 0; m.train()
for ep in range(a.epochs):
    random.Random(ep).shuffle(data); run = 0.0
    for i, d in enumerate(data):
        inp = encode(proc, load_image(d["image"]), d["facts"], d["target"]).to(m.device)
        loss = m(**inp).loss / a.accum; loss.backward(); run += loss.item() * a.accum; step += 1
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
            print(f"epoch {ep} {i+1}/{len(data)} loss {run/a.accum:.4f}", flush=True); run = 0.0
m.save_pretrained(a.out); print("adaptateur enregistre dans", a.out)
