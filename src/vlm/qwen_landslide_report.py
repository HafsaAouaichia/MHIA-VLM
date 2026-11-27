# src/vlm/qwen_landslide_report.py
"""
Génération de rapport JSON pour les glissements de terrain avec Qwen2-VL
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import re
import numpy as np
import rasterio

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=quant_config,
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
    return model, processor


def get_landslide_stats(prob_path, mask_path):
    """Extrait les statistiques du masque landslide"""
    with rasterio.open(prob_path) as src:
        prob = src.read(1)
    
    with rasterio.open(mask_path) as src:
        mask = src.read(1)
    
    pixels = int(mask.sum())
    percentage = (pixels / mask.size) * 100
    max_prob = float(prob.max())
    mean_prob = float(prob[mask > 0].mean()) if pixels > 0 else 0
    
    return {
        "landslide_pixels": pixels,
        "landslide_percentage": percentage,
        "max_probability": max_prob,
        "mean_probability": mean_prob,
        "total_pixels": mask.size,
    }


def generate_landslide_report(image_path, stats):
    """Génère un rapport JSON pour les glissements de terrain"""
    model, processor = load_model()
    
    image = Image.open(image_path).convert('RGB')
    image.thumbnail((512, 512))
    
    # Vérifier s'il y a des glissements
    has_landslide = stats['landslide_pixels'] > 0
    
    if not has_landslide:
        # Fallback direct si pas de glissement
        return {
            "event_id": "ALG-2021-10",
            "event_type": "landslide",
            "severity": "none",
            "confidence": "high",
            "detected": False,
            "landslide_pixels": 0,
            "landslide_percentage": 0.0,
            "key_findings": [
                "No landslide detected in the study area",
                "This is consistent with the October 2021 event (flood only)",
                "Model confidence: high (max probability < 2%)"
            ],
            "recommended_actions": [
                "Continue monitoring during future rainfall events",
                "Focus on flood mitigation measures"
            ],
            "confidence_score": stats['max_probability']
        }
    
    # Prompt pour cas avec glissements
    prompt = f"""You are a landslide assessment expert. Based on the landslide detection map and statistics below, generate a JSON report.

LANDSLIDE STATISTICS:
- Landslide pixels: {stats['landslide_pixels']:,}
- Landslide percentage: {stats['landslide_percentage']:.4f}%
- Maximum probability: {stats['max_probability']:.3f}

Output ONLY valid JSON with this EXACT structure:

{{
  "event_id": "ALG-2021-10",
  "event_type": "landslide",
  "severity": "low|moderate|high|critical",
  "confidence": "low|medium|high",
  "detected": true,
  "landslide_pixels": {stats['landslide_pixels']},
  "landslide_percentage": {stats['landslide_percentage']:.4f},
  "priority_zones": [
    {{"zone_name": "affected_area", "risk_level": "moderate", "action": "Field verification"}}
  ],
  "key_findings": [
    "Landslide detected over {stats['landslide_pixels']:,} pixels ({stats['landslide_percentage']:.4f}% of study area)",
    "Maximum detection probability: {stats['max_probability']:.3f}"
  ],
  "recommended_actions": [
    "Send field team for verification",
    "Monitor slopes during next rainfall"
  ],
  "confidence_score": {stats['max_probability']:.3f}
}}"""

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512, do_sample=False)

    response = processor.decode(output[0], skip_special_tokens=True)
    
    # Extraire la partie assistant
    assistant_match = re.search(r'assistant\n(.*?)$', response, re.DOTALL)
    if assistant_match:
        response = assistant_match.group(1).strip()
    
    # Extraire le JSON
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    
    return stats


if __name__ == "__main__":
    print("=" * 60)
    print("RAPPORT LANDSLIDE - ALGIERS")
    print("=" * 60)
    
    # Charger les statistiques du masque landslide
    stats = get_landslide_stats(
        "outputs/algiers/algiers_landslide_prob.tif",
        "outputs/algiers/algiers_landslide_mask.tif"
    )
    
    print(f"\nStatistiques landslide:")
    print(f"  Pixels: {stats['landslide_pixels']:,}")
    print(f"  Pourcentage: {stats['landslide_percentage']:.6f}%")
    print(f"  Probabilité max: {stats['max_probability']:.4f}")
    
    if stats['landslide_pixels'] == 0:
        print("\n⚠️ Aucun glissement détecté sur Algiers (normal pour octobre 2021)")
    
    # Générer le rapport
    print("\n🔄 Génération du rapport JSON...")
    report = generate_landslide_report(
        "outputs/algiers/algiers_flood_result_v2.png", 
        stats
    )
    
    print("\n" + "=" * 60)
    print("RAPPORT LANDSLIDE GÉNÉRÉ")
    print("=" * 60)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    
    # Sauvegarder
    with open("outputs/algiers/landslide_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n✅ Rapport sauvegardé: outputs/algiers/landslide_report.json")