# src/comparison/benchmark_vlm_approaches.py
"""
Comparaison des 3 approches VLM
- Approche A: LLaVA fine-tuné seul
- Approche B: Q-Former + LLM frozen
- Approche C: SegFormer + LLaVA combiné
"""
import torch
import time
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_PATH = "outputs/algiers/algiers_flood_result_v2.png"
GROUND_TRUTH_PATH = "outputs/algiers/detection_stats.json"

# Charger la vérité terrain (vos stats Algiers)
with open(GROUND_TRUTH_PATH, "r") as f:
    ground_truth = json.load(f)


# ============================================================
# APPROCHE A: LLaVA fine-tuné seul
# ============================================================

def load_llava_finetuned():
    """Charge votre modèle LLaVA fine-tuné depuis Kaggle"""
    from transformers import LlavaForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    
    print("Chargement LLaVA fine-tuné...")
    base_model = LlavaForConditionalGeneration.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        torch_dtype=torch.float16,
        device_map="auto",
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(base_model, "models/llava-onevision-fine-tuning")
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    return model, processor


def approach_a_llava():
    """Approche A: LLaVA fine-tuné seul"""
    model, processor = load_llava_finetuned()
    
    image = Image.open(IMAGE_PATH).convert('RGB')
    prompt = "Analyze this flood map and generate a JSON situation report."
    
    # Mesurer temps et mémoire
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512)
    
    inference_time = time.time() - start_time
    vram_used = torch.cuda.max_memory_allocated() / 1e9
    
    response = processor.decode(output[0], skip_special_tokens=True)
    
    return {
        "time": inference_time,
        "vram_gb": vram_used,
        "response": response,
        "success": True
    }


# ============================================================
# APPROCHE B: Q-Former + LLM frozen
# ============================================================

def load_qformer_llm():
    """Charge Q-Former + LLM frozen"""
    from src.vlm.qformer import QFormer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Chargement Q-Former + LLM frozen...")
    qformer = QFormer()
    llm = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-1.5B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
        load_in_4bit=True,
    )
    # Geler le LLM
    for param in llm.parameters():
        param.requires_grad = False
    
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    return qformer, llm, tokenizer


def approach_b_qformer_llm():
    """Approche B: Q-Former + LLM frozen"""
    qformer, llm, tokenizer = load_qformer_llm()
    
    # Simuler des features visuelles (dans la réalité, sortie de SegFormer)
    visual_features = torch.randn(1, 1024, 768).to(DEVICE)
    prompt = "Generate a flood situation report in JSON format."
    
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    
    # Q-Former forward
    query_tokens = qformer(visual_features)
    
    # Tokenizer le prompt
    text_tokens = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    # Concaténer
    combined = torch.cat([query_tokens, text_tokens.input_ids], dim=1)
    
    with torch.no_grad():
        output = llm.generate(inputs_embeds=combined, max_new_tokens=256)
    
    inference_time = time.time() - start_time
    vram_used = torch.cuda.max_memory_allocated() / 1e9
    
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    
    return {
        "time": inference_time,
        "vram_gb": vram_used,
        "response": response,
        "success": True
    }


# ============================================================
# APPROCHE C: SegFormer + LLaVA combiné
# ============================================================

def approach_c_segformer_llava():
    """Approche C: SegFormer (détection) + LLaVA (rapport enrichi)"""
    from src.models.segformer_22ch import build_segformer_22ch
    from src.vlm.infer_algiers import load_algiers_data, run_inference
    
    print("Approche C: SegFormer + LLaVA...")
    
    # 1. SegFormer pour la détection
    model_seg = build_segformer_22ch().to(DEVICE)
    state = torch.load("outputs/best_segformer_flood_full.pt", map_location=DEVICE)
    model_seg.load_state_dict(state)
    model_seg.eval()
    
    # Charger et inférer
    patches, coords, _, _, _ = load_algiers_data()
    prob_map, flood_map = run_inference(model_seg, patches, coords)
    
    # Calculer statistiques
    flood_pixels = int(flood_map.sum())
    flood_percentage = flood_map.mean() * 100
    
    # 2. LLaVA avec contexte enrichi
    model_llava, processor = load_llava_finetuned()
    image = Image.open(IMAGE_PATH).convert('RGB')
    
    prompt = f"""Generate a flood situation report in JSON format.

Detection statistics (from SegFormer model, IoU=0.787):
- Flooded pixels: {flood_pixels:,}
- Flood percentage: {flood_percentage:.4f}%
- Model confidence: high

Use these statistics in your report."""
    
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model_llava.generate(**inputs, max_new_tokens=512)
    
    inference_time = time.time() - start_time
    vram_used = torch.cuda.max_memory_allocated() / 1e9
    
    response = processor.decode(output[0], skip_special_tokens=True)
    
    return {
        "time": inference_time,
        "vram_gb": vram_used,
        "response": response,
        "stats": {"flood_pixels": flood_pixels, "flood_percentage": flood_percentage},
        "success": True
    }


# ============================================================
# COMPARAISON ET VISUALISATION
# ============================================================

def parse_json_from_response(response):
    """Extraire le JSON de la réponse"""
    import re
    match = re.search(r'\{.*\}', response, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            return None
    return None


def compute_quality_score(response, ground_truth):
    """Score de qualité basé sur la présence des champs clés"""
    parsed = parse_json_from_response(response)
    if not parsed:
        return 0
    
    # Vérifier les champs obligatoires
    required_fields = ['severity', 'confidence', 'recommended_actions']
    score = sum(1 for f in required_fields if f in parsed) / len(required_fields)
    
    return score


def run_benchmark():
    """Exécute et compare les 3 approches"""
    results = {}
    
    print("=" * 60)
    print("BENCHMARK VLM - 3 APPROCHES")
    print("=" * 60)
    
    # Approche A
    print("\n📊 Approche A: LLaVA fine-tuné seul...")
    try:
        results['A_LLaVA'] = approach_a_llava()
        results['A_LLaVA']['quality'] = compute_quality_score(
            results['A_LLaVA']['response'], ground_truth
        )
        print(f"   ✅ Temps: {results['A_LLaVA']['time']:.2f}s, VRAM: {results['A_LLaVA']['vram_gb']:.2f}GB, Qualité: {results['A_LLaVA']['quality']:.2f}")
    except Exception as e:
        results['A_LLaVA'] = {'success': False, 'error': str(e)}
        print(f"   ❌ Erreur: {e}")
    
    # Approche B
    print("\n📊 Approche B: Q-Former + LLM frozen...")
    try:
        results['B_QFormer_LLM'] = approach_b_qformer_llm()
        results['B_QFormer_LLM']['quality'] = compute_quality_score(
            results['B_QFormer_LLM']['response'], ground_truth
        )
        print(f"   ✅ Temps: {results['B_QFormer_LLM']['time']:.2f}s, VRAM: {results['B_QFormer_LLM']['vram_gb']:.2f}GB, Qualité: {results['B_QFormer_LLM']['quality']:.2f}")
    except Exception as e:
        results['B_QFormer_LLM'] = {'success': False, 'error': str(e)}
        print(f"   ❌ Erreur: {e}")
    
    # Approche C
    print("\n📊 Approche C: SegFormer + LLaVA combiné...")
    try:
        results['C_SegFormer_LLaVA'] = approach_c_segformer_llava()
        results['C_SegFormer_LLaVA']['quality'] = compute_quality_score(
            results['C_SegFormer_LLaVA']['response'], ground_truth
        )
        print(f"   ✅ Temps: {results['C_SegFormer_LLaVA']['time']:.2f}s, VRAM: {results['C_SegFormer_LLaVA']['vram_gb']:.2f}GB, Qualité: {results['C_SegFormer_LLaVA']['quality']:.2f}")
    except Exception as e:
        results['C_SegFormer_LLaVA'] = {'success': False, 'error': str(e)}
        print(f"   ❌ Erreur: {e}")
    
    return results


def plot_comparison(results):
    """Visualisation des résultats"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Comparaison des 3 approches VLM", fontsize=14, fontweight='bold')
    
    approaches = ['LLaVA seul', 'Q-Former+LLM', 'SegFormer+LLaVA']
    colors = ['blue', 'orange', 'green']
    
    # Temps d'inférence
    times = [results.get('A_LLaVA', {}).get('time', 0),
             results.get('B_QFormer_LLM', {}).get('time', 0),
             results.get('C_SegFormer_LLaVA', {}).get('time', 0)]
    axes[0].bar(approaches, times, color=colors)
    axes[0].set_ylabel('Temps (s)')
    axes[0].set_title('Temps d\'inférence')
    axes[0].set_ylim(0, max(times) * 1.2 if times else 10)
    
    # VRAM utilisée
    vram = [results.get('A_LLaVA', {}).get('vram_gb', 0),
            results.get('B_QFormer_LLM', {}).get('vram_gb', 0),
            results.get('C_SegFormer_LLaVA', {}).get('vram_gb', 0)]
    axes[1].bar(approaches, vram, color=colors)
    axes[1].set_ylabel('VRAM (GB)')
    axes[1].set_title('Utilisation mémoire')
    axes[1].axhline(y=6, color='red', linestyle='--', label='Limite RTX 3060 (6GB)')
    axes[1].legend()
    
    # Qualité JSON
    quality = [results.get('A_LLaVA', {}).get('quality', 0),
               results.get('B_QFormer_LLM', {}).get('quality', 0),
               results.get('C_SegFormer_LLaVA', {}).get('quality', 0)]
    axes[2].bar(approaches, quality, color=colors)
    axes[2].set_ylabel('Score de qualité')
    axes[2].set_title('Qualité du JSON généré')
    axes[2].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig("outputs/vlm_benchmark_comparison.png", dpi=150)
    plt.close()
    print("\n✅ Figure sauvegardée: outputs/vlm_benchmark_comparison.png")


if __name__ == "__main__":
    print("=" * 60)
    print("BENCHMARK DES 3 APPROCHES VLM")
    print("=" * 60)
    
    results = run_benchmark()
    plot_comparison(results)
    
    # Résumé
    print("\n" + "=" * 60)
    print("RÉSUMÉ DES RÉSULTATS")
    print("=" * 60)
    
    best_approach = max(results, key=lambda x: results[x].get('quality', 0) if results[x].get('success') else 0)
    best_name = {
        'A_LLaVA': 'LLaVA fine-tuné seul',
        'B_QFormer_LLM': 'Q-Former + LLM frozen',
        'C_SegFormer_LLaVA': 'SegFormer + LLaVA combiné'
    }.get(best_approach, 'Inconnu')
    
    print(f"\n🏆 Meilleure approche: {best_name}")
    print(f"   Score de qualité: {results[best_approach]['quality']:.2f}")
    print(f"   Temps: {results[best_approach]['time']:.2f}s")
    print(f"   VRAM: {results[best_approach]['vram_gb']:.2f}GB")
    
    print("\n✅ Benchmark terminé")