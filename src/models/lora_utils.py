"""Chargement correct de l'adaptateur LoRA Qwen2-VL (cles entrainees avec une autre version de transformers).
Utilisation (src/models/loaders.py) :
    from src.models.lora_utils import load_lora_fixed
    m = load_lora_fixed(base, "src/models/qwen_mhia_lora") if os.path.exists(lora) else base
"""
import re
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file

def load_lora_fixed(base_model, lora_dir):
    model = PeftModel.from_pretrained(base_model, lora_dir)
    raw = load_file(lora_dir + "/adapter_model.safetensors")
    fixed = {}
    for k, v in raw.items():
        m = re.search(r"layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_([AB])\.weight", k)
        if m:
            fixed[f"base_model.model.model.layers.{m.group(1)}.self_attn.{m.group(2)}_proj.lora_{m.group(3)}.weight"] = v
    set_peft_model_state_dict(model, fixed)
    norms = [p.float().norm().item() for n, p in model.named_parameters() if "lora_B" in n]
    if not norms or max(norms) == 0:
        raise RuntimeError("Adaptateur LoRA non charge (lora_B nul)")
    model.eval()
    return model
