# zero_shot_test_fixed.py
"""
Test zero-shot avec le bon format de prompt pour Qwen2-VL
"""
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import json
import re
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Quantization config
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
)

print("Chargement du modèle Qwen2-VL de base...")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-2B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",
    quantization_config=quant_config,
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
print("✅ Modèle chargé\n")

# Charger et redimensionner l'image
print("Chargement de l'image...")
image = Image.open("outputs/algiers/algiers_flood_result_v2.png").convert('RGB')
image.thumbnail((512, 512))
print(f"Taille image: {image.size}\n")

# ============================================================
# TEST 1: Prompt simple avec le bon template
# ============================================================
print("=" * 50)
print("TEST 1: Prompt simple")
print("=" * 50)

# Utiliser le format attendu par Qwen2-VL
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {
                "type": "text",
                "text": "What do you see in this image? Describe briefly."
            }
        ]
    }
]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"Prompt formaté:\n{text[:200]}...\n")

inputs = processor(text=[text], images=[image], return_tensors="pt").to(DEVICE)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=100, do_sample=False)

response = processor.decode(output[0], skip_special_tokens=True)
print(f"Réponse:\n{response}\n")

# ============================================================
# TEST 2: Demande JSON spécifique
# ============================================================
print("=" * 50)
print("TEST 2: Demande JSON spécifique")
print("=" * 50)

messages2 = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {
                "type": "text",
                "text": """Based on this flood detection map, generate a JSON object with the following structure. Do not include any other text, only the JSON.

{
  "severity": "low|moderate|high|critical",
  "confidence": "low|medium|high",
  "affected_area_km2": 0.0,
  "recommended_actions": ["action1", "action2"]
}"""
            }
        ]
    }
]

text2 = processor.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
inputs2 = processor(text=[text2], images=[image], return_tensors="pt").to(DEVICE)

with torch.no_grad():
    output2 = model.generate(**inputs2, max_new_tokens=200, do_sample=False)

response2 = processor.decode(output2[0], skip_special_tokens=True)
print(f"Réponse brute:\n{response2}\n")

# Extraire le JSON
try:
    match = re.search(r'\{.*\}', response2, re.DOTALL)
    if match:
        result = json.loads(match.group())
        print("✅ JSON extrait:")
        print(json.dumps(result, indent=2))
    else:
        print("❌ Aucun JSON trouvé")
        print("Réponse complète:")
        print(response2)
except json.JSONDecodeError as e:
    print(f"❌ Erreur JSON: {e}")

# ============================================================
# TEST 3: Texte seulement (sans image)
# ============================================================
print("\n" + "=" * 50)
print("TEST 3: Texte seulement")
print("=" * 50)

messages3 = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": """Generate a JSON flood report with:
- severity: "moderate"
- confidence: "high"
- affected_area_km2: 0.89
- recommended_actions: ["Monitor El Harrach", "Issue advisory"]

Output ONLY the JSON, no other text."""
            }
        ]
    }
]

text3 = processor.apply_chat_template(messages3, tokenize=False, add_generation_prompt=True)
inputs3 = processor(text=[text3], return_tensors="pt").to(DEVICE)

with torch.no_grad():
    output3 = model.generate(**inputs3, max_new_tokens=200, do_sample=False)

response3 = processor.decode(output3[0], skip_special_tokens=True)
print(f"Réponse:\n{response3}")

print("\n" + "=" * 50)
print("✅ Tests terminés")
print("=" * 50)