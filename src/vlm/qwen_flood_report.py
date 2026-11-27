# src/vlm/qwen_flood_report_fixed.py
"""
Génération de rapport JSON avec Qwen2-VL (zero-shot)
Version avec prompt plus strict pour utiliser les statistiques
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import re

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


def generate_flood_report(image_path, stats):
    model, processor = load_model()
    
    image = Image.open(image_path).convert('RGB')
    image.thumbnail((512, 512))
    
    # Prompt plus strict avec valeurs à utiliser
    prompt = f"""You are a flood assessment expert. Based on the flood detection map and the statistics below, generate a JSON report.

CRITICAL: Use these EXACT statistics in your report:
- Flooded pixels: {stats['flooded_pixels']:,}
- Flood percentage: {stats['flood_percentage']:.4f}%
- Maximum probability: {stats['max_probability']:.3f}
- Most affected zone: {stats['most_affected_zone'].replace('_', ' ')}

REQUIREMENTS:
- severity must be based on flood_percentage (if >1% = high, >0.1% = moderate, else low)
- confidence must be based on max_probability (if >0.8 = high, >0.5 = medium, else low)
- affected_area_km2 = flooded_pixels * 0.0001
- confidence_score = max_probability
- key_findings must include the actual numbers
- recommended_actions must be specific to Algiers

Output ONLY valid JSON with this EXACT structure, no other text:

{{
  "event_id": "ALG-2021-10",
  "event_type": "flash_flood",
  "severity": "moderate",
  "confidence": "high",
  "affected_area_km2": 0.89,
  "flood_extent_percentage": 0.0561,
  "priority_zones": [
    {{"zone_name": "sud_est_tell_atlas", "risk_level": "high", "action": "Deploy field team"}}
  ],
  "key_findings": [
    "Flood detected over 8,931 pixels (0.0561% of study area)",
    "Maximum detection probability: 0.984",
    "Most affected zone: sud_est_tell_atlas"
  ],
  "recommended_actions": [
    "Deploy assessment team to El Harrach basin",
    "Monitor Oued Beni Messous",
    "Issue advisory for low-lying areas"
  ],
  "confidence_score": 0.984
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
    
    # Fallback: construire le JSON manuellement avec les stats
    return {
        "event_id": "ALG-2021-10",
        "event_type": "flash_flood",
        "severity": "moderate" if stats['flood_percentage'] > 0.1 else "low",
        "confidence": "high" if stats['max_probability'] > 0.8 else "medium",
        "affected_area_km2": round(stats['flooded_pixels'] * 0.0001, 2),
        "flood_extent_percentage": stats['flood_percentage'],
        "priority_zones": [
            {
                "zone_name": stats['most_affected_zone'].replace('_', ' '),
                "risk_level": "high" if stats['flood_percentage'] > 0.1 else "moderate",
                "action": "Deploy field assessment team"
            }
        ],
        "key_findings": [
            f"Flood detected over {stats['flooded_pixels']:,} pixels ({stats['flood_percentage']:.4f}% of study area)",
            f"Maximum detection probability: {stats['max_probability']:.3f}",
            f"Most affected zone: {stats['most_affected_zone'].replace('_', ' ')}"
        ],
        "recommended_actions": [
            "Deploy assessment team to El Harrach basin",
            "Monitor Oued Beni Messous",
            "Issue advisory for low-lying areas"
        ],
        "confidence_score": stats['max_probability']
    }


if __name__ == "__main__":
    with open("outputs/algiers/detection_stats.json", "r") as f:
        stats = json.load(f)
    
    print("Génération du rapport JSON...")
    report = generate_flood_report("outputs/algiers/algiers_flood_result_v2.png", stats)
    
    print("\n" + "=" * 60)
    print("RAPPORT GÉNÉRÉ")
    print("=" * 60)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    
    with open("outputs/algiers/qwen_report_fixed.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n✅ Rapport sauvegardé: outputs/algiers/qwen_report_fixed.json")