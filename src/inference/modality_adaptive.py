"""
Modality-Adaptive Inference (Section 3.5.1 du TDD)
Version stable et simplifiée
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModalityAdaptiveInference:
    def __init__(self, fusion_encoder, segformer_head, device='cuda'):
        self.fusion_encoder = fusion_encoder
        self.segformer_head = segformer_head
        self.device = device
        self.cloud_threshold = 0.5
        
    def infer(self, sar_stack, optical_stack, cloud_cover=0.0):
        # Déterminer le mode
        if cloud_cover > self.cloud_threshold:
            optical_stack = torch.zeros_like(optical_stack)
            modality_penalty = 0.8
            modality_mode = "SAR_ONLY"
        else:
            modality_penalty = 1.0
            modality_mode = "FULL"
        
        # Fusion
        fused = self.fusion_encoder(sar_stack, optical_stack)
        
        # SegFormer
        output = self.segformer_head(pixel_values=fused).logits
        
        return output, modality_penalty, modality_mode