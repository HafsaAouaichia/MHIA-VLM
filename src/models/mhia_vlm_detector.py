# src/models/mhia_vlm_detector.py
"""
Architecture EXACTE du modèle de votre binôme
MHIAVLMDetectorV4 - Copie conforme du code original
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ============================================================
# Classes de base (copiées du code de votre binôme)
# ============================================================

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.down  = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down: identity = self.down(x)
        return self.relu(out + identity)


def make_res_layer(in_ch, out_ch, n_blocks, stride=1):
    layers = [ResBlock(in_ch, out_ch, stride)]
    for _ in range(1, n_blocks):
        layers.append(ResBlock(out_ch, out_ch))
    return nn.Sequential(*layers)


class OpticalEncoder(nn.Module):
    def __init__(self, in_ch=13, feat_dim=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = make_res_layer(64, 64, 3, stride=1)
        self.drop1  = nn.Dropout2d(p=0.1)
        self.layer2 = make_res_layer(64, 128, 4, stride=2)
        self.drop2  = nn.Dropout2d(p=0.1)
        self.proj   = nn.Conv2d(128, feat_dim, 1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.drop1(x)
        x = self.layer2(x)
        x = self.drop2(x)
        feat = self.proj(x)
        probs = F.softmax(feat, dim=1)
        u_opt = -(probs * (probs + 1e-8).log()).sum(dim=1)
        u_flat = u_opt.flatten(1)
        u_min  = u_flat.min(1)[0][:, None, None]
        u_max  = u_flat.max(1)[0][:, None, None]
        u_opt  = (u_opt - u_min) / (u_max - u_min + 1e-8)
        return feat, u_opt


class TerrainEncoder(nn.Module):
    def __init__(self, in_ch=4, feat_dim=256):
        super().__init__()
        self.enc = nn.Sequential(
            ConvBNReLU(in_ch, 32),
            ConvBNReLU(32, 64, stride=2),
            ConvBNReLU(64, 128, stride=2),
            nn.Conv2d(128, feat_dim, 1),
        )
    def forward(self, x, target_hw):
        return F.interpolate(self.enc(x), size=target_hw, mode="bilinear", align_corners=False)


class SAREncoder(nn.Module):
    def __init__(self, in_ch=5, feat_dim=256, dropout_p=0.1):
        super().__init__()
        self.speckle_filter = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(32, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AvgPool2d(2, stride=2),
        )
        self.layer1 = nn.Sequential(
            ConvBNReLU(32, 64),
            ConvBNReLU(64, 64),
        )
        self.pool1 = nn.AvgPool2d(2, stride=2)
        self.drop1 = nn.Dropout2d(p=dropout_p)
        self.layer2 = nn.Sequential(
            ConvBNReLU(64, 128, stride=2),
            ConvBNReLU(128, 128),
        )
        self.drop2 = nn.Dropout2d(p=dropout_p)
        self.proj = nn.Conv2d(128, feat_dim, 1)
        self.unc_head = nn.Sequential(
            nn.Conv2d(feat_dim, 64, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_sar):
        x_filtered = x_sar.clone()
        x_filtered[:, :2] = self.speckle_filter(x_sar[:, :2])
        x = self.stem(x_filtered)
        x = self.layer1(x)
        x = self.pool1(x)
        x = self.drop1(x)
        x = self.layer2(x)
        x = self.drop2(x)
        feat = self.proj(x)
        u_sar = self.unc_head(feat).squeeze(1)
        return feat, u_sar


class CrossModalAttentionFusion(nn.Module):
    def __init__(self, feat_dim=256, n_heads=8, beta=2.0, alpha=1.0, role='sar_optical'):
        super().__init__()
        self.feat_dim = feat_dim
        self.n_heads = n_heads
        self.head_dim = feat_dim // n_heads
        self.beta = beta
        self.alpha = alpha
        self.role = role
        self.q_prim = nn.Linear(feat_dim, feat_dim)
        self.k_sec = nn.Linear(feat_dim, feat_dim)
        self.v_sec = nn.Linear(feat_dim, feat_dim)
        self.q_sec = nn.Linear(feat_dim, feat_dim)
        self.k_prim = nn.Linear(feat_dim, feat_dim)
        self.v_prim = nn.Linear(feat_dim, feat_dim)
        self.out_proj = nn.Linear(feat_dim * 2, feat_dim)
        self.norm_p = nn.LayerNorm(feat_dim)
        self.norm_s = nn.LayerNorm(feat_dim)

    def _attn(self, Q, K, V, gamma_seq=None):
        B, N, C = Q.shape
        h, d = self.n_heads, self.head_dim
        Q = Q.view(B, N, h, d).transpose(1, 2)
        K = K.view(B, N, h, d).transpose(1, 2)
        V = V.view(B, N, h, d).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d)
        if gamma_seq is not None:
            gamma = gamma_seq.unsqueeze(1).unsqueeze(-1)
            scores = scores * gamma
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)
        return out.transpose(1, 2).contiguous().view(B, N, C)

    def forward(self, primary, secondary, u_primary, u_secondary=None):
        B, C, H, W = primary.shape
        if secondary.shape[-2:] != (H, W):
            secondary = F.interpolate(secondary, size=(H, W), mode="bilinear", align_corners=False)
        if u_secondary is not None and u_secondary.shape[-2:] != (H, W):
            u_secondary = F.interpolate(u_secondary.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
        p_seq = primary.flatten(2).transpose(1, 2)
        s_seq = secondary.flatten(2).transpose(1, 2)
        u_p_flat = u_primary.flatten(1)
        gamma_p = 1.0 + self.beta * u_p_flat
        if u_secondary is not None:
            u_s_flat = u_secondary.flatten(1)
            gamma_s = torch.clamp(1.0 - self.alpha * u_s_flat, min=0.1)
        else:
            gamma_s = None
        p_att = self.norm_p(p_seq + self._attn(self.q_prim(p_seq), self.k_sec(s_seq), self.v_sec(s_seq), gamma_seq=gamma_p))
        s_att = self.norm_s(s_seq + self._attn(self.q_sec(s_seq), self.k_prim(p_seq), self.v_prim(p_seq), gamma_seq=gamma_s))
        fused = self.out_proj(torch.cat([p_att, s_att], dim=-1))
        return fused.transpose(1, 2).view(B, C, H, W)


class SegFormerDecoder(nn.Module):
    def __init__(self, feat_dim=256, embed_dim=128, num_classes=2):
        super().__init__()
        self.decode = nn.Sequential(
            ConvBNReLU(feat_dim, embed_dim * 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(embed_dim * 2, embed_dim),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBNReLU(embed_dim, embed_dim // 2),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        )
        self.dropout = nn.Dropout2d(p=0.1)
        self.head = nn.Conv2d(embed_dim // 2, num_classes, 1)

    def forward(self, Z, target_hw):
        x = self.head(self.decode(Z))
        if x.shape[-2:] != target_hw:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return x


class TernaryDisambiguationHead(nn.Module):
    def __init__(self, feat_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(feat_dim, 256, 1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 1),
        )

    def forward(self, Z, p_flood, p_landslide):
        ternary_logits = self.mlp(Z)
        ambiguous_mask = (p_flood > 0.35) & (p_landslide > 0.35)
        return ternary_logits, ambiguous_mask


# ============================================================
# MODÈLE COMPLET - MHIAVLMDetectorV4
# ============================================================

class MHIAVLMDetectorV4(nn.Module):
    def __init__(self, feat_dim=256, dropout_p=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.sar_encoder = SAREncoder(in_ch=5, feat_dim=feat_dim, dropout_p=dropout_p)
        self.opt_encoder = OpticalEncoder(in_ch=13, feat_dim=feat_dim)
        self.ter_encoder = TerrainEncoder(in_ch=4, feat_dim=feat_dim)
        self.fusion_sar = CrossModalAttentionFusion(feat_dim=feat_dim, n_heads=8, role='sar_optical')
        self.fusion_ter = CrossModalAttentionFusion(feat_dim=feat_dim, n_heads=8, role='optical_terrain')
        self.ls_decoder = SegFormerDecoder(feat_dim=feat_dim, num_classes=2)
        self.fl_decoder = SegFormerDecoder(feat_dim=feat_dim, num_classes=2)
        self.ternary_head = TernaryDisambiguationHead(feat_dim=feat_dim)

    def forward(self, x, avail_mask=None):
        B, _, H, W = x.shape
        x_sar = x[:, 0:5]
        x_opt = x[:, 5:18]
        x_ter = x[:, 18:22]

        sar_feat, u_sar = self.sar_encoder(x_sar)
        opt_feat, u_opt = self.opt_encoder(x_opt)
        feat_hw = opt_feat.shape[-2:]
        ter_feat = self.ter_encoder(x_ter, feat_hw)

        fused_opt = self.fusion_sar(primary=opt_feat, secondary=sar_feat, u_primary=u_opt, u_secondary=u_sar)
        Z = self.fusion_ter(primary=fused_opt, secondary=ter_feat, u_primary=u_opt, u_secondary=None)

        ls_logits = self.ls_decoder(Z, (H, W))
        fl_logits = self.fl_decoder(Z, (H, W))
        p_ls = F.softmax(ls_logits, dim=1)[:, 1]
        p_fl = F.softmax(fl_logits, dim=1)[:, 1]
        Z_up = F.interpolate(Z, size=(H, W), mode='bilinear', align_corners=False)
        ternary_logits, ambiguous_mask = self.ternary_head(Z_up, p_fl, p_ls)

        return {
            'landslide_logits': ls_logits,
            'flood_logits': fl_logits,
            'ternary_logits': ternary_logits,
            'ambiguous_mask': ambiguous_mask,
            'Z': Z,
            'u_opt': u_opt,
            'u_sar': u_sar,
        }


def load_binome_model(device):
    """Charge le modèle du binôme avec les poids"""
    model = MHIAVLMDetectorV4(feat_dim=256, dropout_p=0.1).to(device)
    
    checkpoint = torch.load("outputs/landslide_model.pth", map_location=device)
    
    # Nettoyer les clés (enlever 'model.' si présent)
    new_state_dict = {}
    for key, value in checkpoint.items():
        new_key = key
        if key.startswith('model.'):
            new_key = key[6:]
        new_state_dict[new_key] = value
    
    model.load_state_dict(new_state_dict, strict=False)
    print("✅ Modèle binôme chargé avec succès")
    
    model.eval()
    return model