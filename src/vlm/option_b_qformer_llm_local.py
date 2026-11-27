# src/vlm/option_b_qformer_llm_local.py
# Version améliorée - parsing JSON garanti

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import json
import time
import sys
import os
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ============================================================
# 1. Q-FORMER
# ============================================================
class QFormer(nn.Module):
    def __init__(self, hidden_dim=512, num_queries=32, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
    
    def forward(self, visual_features):
        B = visual_features.shape[0]
        queries = self.query_tokens.expand(B, -1, -1)
        
        attn_out, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(queries + attn_out)
        
        cross_out, _ = self.cross_attn(queries, visual_features, visual_features)
        queries = self.norm2(queries + cross_out)
        
        ffn_out = self.ffn(queries)
        queries = self.norm3(queries + ffn_out)
        
        return queries


# ============================================================
# 2. CHARGER LLM
# ============================================================
print("\n📥 Option B: Chargement Q-Former + LLM frozen...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
)

llm = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto",
    quantization_config=quant_config,
)

for param in llm.parameters():
    param.requires_grad = False

print(f"✅ LLM frozen")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
tokenizer.pad_token = tokenizer.eos_token

# ============================================================
# 3. Q-FORMER
# ============================================================
qformer = QFormer(hidden_dim=512, num_queries=32).to(DEVICE)
print(f"Q-Former: {sum(p.numel() for p in qformer.parameters()):,} paramètres")

# ============================================================
# 4. SIMULATION FEATURES VISUELLES
# ============================================================
visual_features = torch.randn(1, 1024, 512).to(DEVICE)

# ============================================================
# 5. INTÉGRATION
# ============================================================
print("\n🔗 Intégration Q-Former + LLM frozen...")

with torch.no_grad():
    query_tokens = qformer(visual_features).to(torch.float16)

# Charger stats
with open("outputs/algiers/detection_stats.json", "r") as f:
    stats = json.load(f)

# ============================================================
# PROMPT AMÉLIORÉ POUR JSON VALIDE
# ============================================================
prompt_text = f"""You are a flood assessment assistant. Based on the statistics below, generate ONLY a valid JSON object. Do not include any other text, explanation, or markdown.

STATISTICS:
- flooded_pixels: {stats['flooded_pixels']}
- flood_percentage: {stats['flood_percentage']}
- max_probability: {stats['max_probability']}
- most_affected_zone: "{stats['most_affected_zone']}"

REQUIRED JSON STRUCTURE (copy this exact format, fill the values):
{{
  "event_type": "flash_flood",
  "severity": "moderate",
  "confidence": "high",
  "affected_area_km2": 0.0,
  "flood_percentage": 0.0,
  "most_affected_zone": "",
  "key_findings": [
    "finding 1",
    "finding 2"
  ],
  "recommended_actions": [
    "action 1",
    "action 2"
  ],
  "confidence_score": 0.0
}}

IMPORTANT RULES:
- severity: "low" if flood_percentage < 0.1, "moderate" if < 1.0, "high" if < 5.0, else "critical"
- confidence: "low" if max_probability < 0.6, "medium" if < 0.8, else "high"
- affected_area_km2 = flooded_pixels * 0.0001
- flood_percentage = use the exact value from statistics
- confidence_score = max_probability
- key_findings: include the actual numbers
- recommended_actions: be specific to Algiers

OUTPUT ONLY THE JSON OBJECT. START WITH {{ AND END WITH }}. NOTHING ELSE."""

print(f"\n📝 Prompt (strict):\n{prompt_text[:500]}...")

text_tokens = tokenizer(prompt_text, return_tensors="pt").to(DEVICE)

# Récupérer la dimension du LLM
llm_hidden_dim = llm.config.hidden_size
print(f"LLM hidden dimension: {llm_hidden_dim}")

# Projeter query tokens à la dimension du LLM
projection = nn.Linear(512, llm_hidden_dim).to(DEVICE)
projection = projection.to(torch.float16)
query_tokens_proj = projection(query_tokens).to(torch.float16)
print(f"Query tokens projetés shape: {query_tokens_proj.shape}")

# Obtenir embeddings texte
text_embeds = llm.get_input_embeddings()(text_tokens.input_ids).to(torch.float16)
print(f"Text embeddings shape: {text_embeds.shape}")

# Concaténer
combined = torch.cat([query_tokens_proj, text_embeds], dim=1)
print(f"Combined shape: {combined.shape}")

# Créer attention mask
attention_mask = torch.ones(combined.shape[0], combined.shape[1], device=DEVICE)

# ============================================================
# 6. INFÉRENCE
# ============================================================
print("\n🚀 Inférence LLM frozen...")

torch.cuda.reset_peak_memory_stats()
start = time.time()

with torch.no_grad():
    output = llm.generate(
        inputs_embeds=combined,
        attention_mask=attention_mask,
        max_new_tokens=512,
        do_sample=False,
    )

elapsed = time.time() - start
vram = torch.cuda.max_memory_allocated() / 1e9

response = tokenizer.decode(output[0], skip_special_tokens=True)

print(f"\n✅ Temps: {elapsed:.2f}s | VRAM: {vram:.2f}GB")
print(f"\n📄 RÉPONSE BRUTE:\n{response}")

# ============================================================
# 7. PARSING JSON AMÉLIORÉ
# ============================================================
def extract_json(text):
    """Extrait le JSON de la réponse même avec du texte autour"""
    # Essayer plusieurs patterns
    patterns = [
        r'\{[^{}]*\}',  # JSON simple
        r'\{.*?\}',     # JSON non greedy
        r'```json\n(.*?)\n```',  # Markdown json block
        r'```\n(.*?)\n```',      # Markdown generic block
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1) if '```' in pattern else match.group())
            except:
                continue
    
    # Chercher le premier { et dernier }
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(text[first_brace:last_brace+1])
        except:
            pass
    
    return None

result_json = extract_json(response)

if result_json:
    print("\n✅ JSON extrait avec succès:")
    print(json.dumps(result_json, indent=2, ensure_ascii=False))
    
    # Vérifier les champs obligatoires
    required_fields = ["event_type", "severity", "confidence", "affected_area_km2", 
                       "flood_percentage", "recommended_actions"]
    missing = [f for f in required_fields if f not in result_json]
    if missing:
        print(f"\n⚠️ Champs manquants: {missing}")
    else:
        print("\n✅ Tous les champs obligatoires sont présents")
else:
    print("\n❌ Aucun JSON valide trouvé dans la réponse")
    print("Réponse brute sauvegardée pour analyse")

# ============================================================
# 8. SAUVEGARDE
# ============================================================
result = {
    "option": "B - Q-Former + LLM frozen (amélioré)",
    "time_seconds": elapsed,
    "vram_gb": vram,
    "llm_hidden_dim": llm_hidden_dim,
    "success": result_json is not None,
    "parsed_json": result_json if result_json else None,
    "raw_response": response[:1000]
}

os.makedirs("outputs/option_b", exist_ok=True)
with open("outputs/option_b/result.json", "w") as f:
    json.dump(result, f, indent=2)

print("\n✅ Résultat sauvegardé: outputs/option_b/result.json")
print("\n" + "=" * 60)
print("✅ Option B terminée")
print("=" * 60)