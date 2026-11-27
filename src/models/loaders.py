"""
Chargement des modeles (Streamlit @st.cache_resource).

Poids deployes = ceux evalues dans l'article :
  inondation : outputs/best_segformer_flood_dropout_fixedmask_s0.pt
  glissement : outputs/best_segformer_landslide_v3_adainit.pt
PINN : onde cinematique (Tanh 5x96) et consolidation de Terzaghi (Tanh 4x64), voir src/pinns/physics_models.py.
VLM : Qwen2-VL-2B en fp16 (pas de quantification 4 bits). Un seul modele en memoire : le modele de base fp16 + l'adaptateur LoRA (distillation de prompt,
outputs/qwen2vl_lora_v2). Le mode zero-shot desactive l'adaptateur (disable_adapter), sans second chargement.
Le rapport structure est produit par regles (src/vlm/sitrep.py) ; le VLM ne redige que la synthese.
"""
import os
import torch
import streamlit as st

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FLOOD_CKPT = "outputs/best_segformer_flood_dropout_fixedmask_s0.pt"
LAND_CKPT = "outputs/best_segformer_landslide_v3_adainit.pt"
VLM_ID = "Qwen/Qwen2-VL-2B-Instruct"
LORA_DIR = "outputs/qwen2vl_lora_v2"
USE_ADAPTER = True


def _load_state(path):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        return raw.get("model_state_dict") or raw.get("model") or raw
    return raw


def _segformer(ckpt):
    from src.models.segformer_22ch import build_segformer_22ch
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt}")
    m = build_segformer_22ch().to(DEVICE)
    missing, unexpected = m.load_state_dict(_load_state(ckpt), strict=False)
    print(f"OK {ckpt} | missing={len(missing)} unexpected={len(unexpected)}")
    m.eval()
    return m


@st.cache_resource
def load_flood_model():
    return _segformer(FLOOD_CKPT)


@st.cache_resource
def load_land_model(checkpoint=None):
    return _segformer(checkpoint or LAND_CKPT)


def _load_first(model, paths, label):
    for ck in paths:
        if os.path.exists(ck):
            model.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=False))
            print(f"OK PINN {label}: {ck}")
            model.eval()
            return model
    raise FileNotFoundError(f"Aucun checkpoint PINN {label} parmi {paths}")


@st.cache_resource
def load_pinn_flood():
    from src.pinns.physics_models import FloodKW
    return _load_first(FloodKW(hidden=96, layers=5).to(DEVICE), ["checkpoints/pinn_flood_kw_v3.pt"], "flood")


@st.cache_resource
def load_pinn_land():
    from src.pinns.physics_models import ConsolidationPINN
    return _load_first(ConsolidationPINN(hidden=64, layers=4).to(DEVICE), ["checkpoints/pinn_consolidation_v3.pt"], "landslide")


def _qwen_base():
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    base = Qwen2VLForConditionalGeneration.from_pretrained(
        VLM_ID, torch_dtype=torch.float16, device_map="auto")
    return base, AutoProcessor.from_pretrained(VLM_ID)


@st.cache_resource
def get_qwen_ft():
    base, proc = _qwen_base()
    if USE_ADAPTER and os.path.exists(LORA_DIR):
        from peft import PeftModel
        return PeftModel.from_pretrained(base, LORA_DIR).eval(), proc
    return base, proc


def get_qwen_zs():
    """Meme modele que get_qwen_ft ; l'adaptateur est desactive a l'appel (adapter=False dans call_vlm)."""
    return get_qwen_ft()


@st.cache_resource
def load_models():
    return load_flood_model(), load_land_model()
