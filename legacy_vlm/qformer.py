# src/vlm/qformer.py
"""
Q-Former: Query-based Transformer (Section 3.5.1 du TDD)
Bridge entre encodeur visuel et LLM
hidden_dim = 768, num_queries = 64, num_heads = 12
"""
import torch
import torch.nn as nn

class QFormer(nn.Module):
    """
    Q-Former avec 64 queries et dimension cachée 768
    hidden_dim doit être divisible par num_heads
    """
    def __init__(self, hidden_dim=768, num_queries=64, num_heads=12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        
        # Learnable query tokens (M=64, d=768) - section 3.5.1
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        
        # Self-attention: query tokens interagissent entre eux
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        
        # Cross-attention: queries attend over visual features from fusion encoder
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
    
    def forward(self, visual_features):
        """
        visual_features: (B, tokens, hidden_dim) - sortie du fusion encoder
        Returns: (B, num_queries, hidden_dim) - query tokens prêts pour le LLM
        """
        B = visual_features.shape[0]
        
        # Expand query tokens to batch
        queries = self.query_tokens.expand(B, -1, -1)
        
        # Self-attention (inter-query interaction)
        attn_out, _ = self.self_attn(queries, queries, queries)
        queries = self.norm1(queries + attn_out)
        
        # Cross-attention (queries attend over visual features)
        cross_out, _ = self.cross_attn(queries, visual_features, visual_features)
        queries = self.norm2(queries + cross_out)
        
        # FFN
        ffn_out = self.ffn(queries)
        queries = self.norm3(queries + ffn_out)
        
        return queries


# def create_visual_features_from_maps(flood_prob_map, landslide_prob_map, hidden_dim=768):



#     """
#     Crée des features visuelles à partir des cartes de probabilité de détection.
#     Simule la sortie du fusion encoder (Section 3.5.1)
    
#     Args:
#         flood_prob_map: np.array (H, W) - carte de probabilité d'inondation
#         landslide_prob_map: np.array (H, W) - carte de probabilité de glissement
#         hidden_dim: dimension cachée (768 pour Q-Former)
    
#     Returns:
#         torch.Tensor (1, num_patches, hidden_dim)
#     """
#     H, W = flood_prob_map.shape
    
#     # Taille des patches (similaire à un ViT)
#     patch_size = 32
#     num_patches_h = H // patch_size
#     num_patches_w = W // patch_size
#     num_patches = num_patches_h * num_patches_w
    
#     # Limiter le nombre de patches pour la mémoire
#     max_patches = 256
#     if num_patches > max_patches:
#         # Prendre un échantillonnage uniforme
#         step_h = num_patches_h / (max_patches_h := int((max_patches * num_patches_h / num_patches)**0.5))
#         step_w = num_patches_w / (max_patches_w := max_patches // max_patches_h)
        
#         visual_features = []
#         for i in range(0, num_patches_h, max(1, int(step_h))):
#             for j in range(0, num_patches_w, max(1, int(step_w))):
#                 if len(visual_features) >= max_patches:
#                     break
                
#                 # Extraire le patch
#                 y1, y2 = i * patch_size, min((i + 1) * patch_size, H)
#                 x1, x2 = j * patch_size, min((j + 1) * patch_size, W)
                
#                 patch_flood = flood_prob_map[y1:y2, x1:x2].mean()
#                 patch_landslide = landslide_prob_map[y1:y2, x1:x2].mean()
#                 patch_flood_max = flood_prob_map[y1:y2, x1:x2].max()
#                 patch_landslide_max = landslide_prob_map[y1:y2, x1:x2].max()
                
#                 # Feature vector pour ce patch
#                 token = torch.tensor([
#                     patch_flood,           # Flood probability
#                     patch_landslide,       # Landslide probability
#                     patch_flood_max,       # Max flood
#                     patch_landslide_max,   # Max landslide
#                     (y1 + y2) / (2 * H),   # Normalized y position
#                     (x1 + x2) / (2 * W),   # Normalized x position
#                 ]).float()
                
#                 # Projeter vers hidden_dim avec un petit MLP (simulé)
#                 token_proj = torch.zeros(hidden_dim)
#                 token_proj[:len(token)] = token
#                 token_proj = token_proj / (token_proj.norm() + 1e-6)
#                 visual_features.append(token_proj)
        
#         visual_features = torch.stack(visual_features).unsqueeze(0)
#     else:
#         # Construction complète de toutes les patches
#         visual_features = []
#         for i in range(num_patches_h):
#             for j in range(num_patches_w):
#                 y1, y2 = i * patch_size, (i + 1) * patch_size
#                 x1, x2 = j * patch_size, (j + 1) * patch_size
                
#                 patch_flood = flood_prob_map[y1:y2, x1:x2]
#                 patch_landslide = landslide_prob_map[y1:y2, x1:x2]
                
#                 token = torch.tensor([
#                     patch_flood.mean(),
#                     patch_landslide.mean(),
#                     patch_flood.max(),
#                     patch_landslide.max(),
#                     patch_flood.std(),
#                     patch_landslide.std(),
#                     i / num_patches_h,
#                     j / num_patches_w,
#                 ]).float()
                
#                 token_proj = torch.zeros(hidden_dim)
#                 token_proj[:len(token)] = token
#                 token_proj = token_proj / (token_proj.norm() + 1e-6)
#                 visual_features.append(token_proj)
        
#         visual_features = torch.stack(visual_features).unsqueeze(0)
    
#     return visual_features.to(DEVICE)


def create_visual_features_from_maps(flood_prob_map, landslide_prob_map, hidden_dim=768, device='cuda'):
    """
    Crée des features visuelles à partir des cartes de probabilité de détection.
    """
    H, W = flood_prob_map.shape
    
    # Taille des patches
    patch_size = 32
    num_patches_h = H // patch_size
    num_patches_w = W // patch_size
    num_patches = num_patches_h * num_patches_w
    
    # Limiter le nombre de patches
    max_patches = 256
    visual_features = []
    
    step_h = max(1, num_patches_h // (int((max_patches * num_patches_h / num_patches)**0.5) + 1))
    step_w = max(1, num_patches_w // (max_patches // (num_patches_h // step_h + 1) + 1))
    
    for i in range(0, num_patches_h, step_h):
        for j in range(0, num_patches_w, step_w):
            if len(visual_features) >= max_patches:
                break
            
            y1, y2 = i * patch_size, min((i + 1) * patch_size, H)
            x1, x2 = j * patch_size, min((j + 1) * patch_size, W)
            
            patch_flood = flood_prob_map[y1:y2, x1:x2].mean()
            patch_landslide = landslide_prob_map[y1:y2, x1:x2].mean()
            patch_flood_max = flood_prob_map[y1:y2, x1:x2].max()
            patch_landslide_max = landslide_prob_map[y1:y2, x1:x2].max()
            
            token = torch.tensor([
                patch_flood,
                patch_landslide,
                patch_flood_max,
                patch_landslide_max,
                (y1 + y2) / (2 * H),
                (x1 + x2) / (2 * W),
            ], device=device).float()  # ← Spécifier device ici
            
            token_proj = torch.zeros(hidden_dim, device=device)
            token_proj[:len(token)] = token
            token_proj = token_proj / (token_proj.norm() + 1e-6)
            visual_features.append(token_proj)
    
    visual_features = torch.stack(visual_features).unsqueeze(0)
    return visual_features.to(device)