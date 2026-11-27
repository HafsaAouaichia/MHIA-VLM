"""
VLM-PINN Coupling Module
Section 3.5.3 du TDD

Ce module implémente le couplage itératif entre :
- Le VLM (LLaVA/Qwen) pour la détection visuelle
- Les PINNs (Shallow Water + Thermo-poro) pour la cohérence physique
"""

import numpy as np
import torch
import json
from typing import Dict, Tuple, Optional
import warnings

# Suppression warning OpenMP
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class VLMPINNCoupling:
    """
    Coupleur VLM-PINN conforme à la section 3.5.3 du TDD
    
    Attributs:
        threshold (float): Seuil de discrepancy (TDD: 0.3)
        alpha (float): Poids du VLM dans la confiance finale (TDD: 0.6)
    """
    
    def __init__(self, threshold: float = 0.3, alpha: float = 0.6):
        """
        Initialise le coupleur
        
        Args:
            threshold: Seuil D = 1 - IoU pour déclencher raffinement (TDD: 0.3)
            alpha: Poids du VLM dans confiance finale (TDD: 0.6)
        """
        self.threshold = threshold
        self.alpha = alpha
        self.coupling_history = []
        
        print("=" * 60)
        print("🔗 VLM-PINN Coupling Module Initialized")
        print("=" * 60)
        print(f"   Threshold (D)  : {self.threshold}")
        print(f"   Alpha (VLM weight): {self.alpha}")
        print("=" * 60)
    
    def compute_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """
        Calcule l'Intersection over Union (IoU) entre deux masques binaires
        
        Args:
            mask1: Premier masque binaire (0/1 ou bool)
            mask2: Second masque binaire (0/1 ou bool)
        
        Returns:
            iou: Float entre 0 et 1
        """
        # S'assurer que les masques sont binaires
        mask1_bool = mask1 > 0.5 if mask1.dtype != bool else mask1
        mask2_bool = mask2 > 0.5 if mask2.dtype != bool else mask2
        
        intersection = np.logical_and(mask1_bool, mask2_bool).sum()
        union = np.logical_or(mask1_bool, mask2_bool).sum()
        
        if union == 0:
            return 1.0  # Pas de pixels → parfait accord
        
        return intersection / union
    
    def compute_discrepancy(self, iou: float) -> float:
        """
        Calcule le discrepancy metric D = 1 - IoU (TDD section 3.5.3)
        
        Args:
            iou: Intersection over Union
        
        Returns:
            discrepancy: D entre 0 et 1
        """
        return 1 - iou
    
    def check_consistency(self, discrepancy: float) -> Tuple[bool, str]:
        """
        Vérifie si la discrepancy dépasse le seuil
        
        Args:
            discrepancy: Valeur D
        
        Returns:
            need_refinement: True si incohérence
            status: "COHÉRENT" ou "INCONSISTANT"
        """
        if discrepancy > self.threshold:
            return True, "INCONSISTANT"
        return False, "COHÉRENT"
    
    def compute_final_confidence(self, vlm_confidence: float, discrepancy: float) -> float:
        """
        Calcule la confiance finale selon formule TDD:
        final_confidence = α·conf_VLM + (1−α)·(1 − D)
        
        Args:
            vlm_confidence: Confiance du VLM (0-1)
            discrepancy: Valeur D (0-1)
        
        Returns:
            final_confidence: Confiance fusionnée (0-1)
        """
        term_vlm = self.alpha * vlm_confidence
        term_pinn = (1 - self.alpha) * (1 - discrepancy)
        final_conf = term_vlm + term_pinn
        
        return np.clip(final_conf, 0, 1)
    
    def generate_augmented_prompt(self, 
                                   vlm_original_prompt: str,
                                   pinn_context: Dict,
                                   discrepancy: float,
                                   most_affected_zone: str = None) -> str:
        """
        Génère un prompt enrichi pour le raffinement VLM
        
        Args:
            vlm_original_prompt: Prompt original du VLM
            pinn_context: Données PINN (hauteur d'eau, FS, etc.)
            discrepancy: Valeur de discrepancy
            most_affected_zone: Zone la plus touchée (optionnel)
        
        Returns:
            augmented_prompt: Prompt enrichi pour re-invocation VLM
        """
        pinn_info = []
        
        if 'water_height' in pinn_context:
            pinn_info.append(f"- Hauteur d'eau PINN : {pinn_context['water_height']:.2f}m")
        if 'fs' in pinn_context:
            pinn_info.append(f"- Facteur de sécurité PINN : {pinn_context['fs']:.3f}")
        if 'temperature' in pinn_context:
            pinn_info.append(f"- Température PINN : {pinn_context['temperature']:.1f}K")
        
        pinn_text = "\n".join(pinn_info) if pinn_info else "- Données PINN non disponibles"
        
        augmented_prompt = f"""
{self._get_system_prompt()}

⚠️ INCOHÉRENCE DÉTECTÉE (D = {discrepancy:.3f} > seuil {self.threshold})

DONNÉES PHYSIQUES (PINN):
{pinn_text}

CONTEXTE TOPOGRAPHIQUE:
{self._get_topography_context(most_affected_zone)}

Veuillez RÉANALYSER l'image en intégrant ces contraintes physiques.
Répondez avec un JSON contenant:
{{
    "revised_assessment": "votre analyse",
    "confidence_adjustment": "augmenté|diminué|inchangé",
    "physics_integrated": true
}}
"""
        return augmented_prompt
    
    def _get_system_prompt(self) -> str:
        """Prompt système pour le VLM"""
        return """Vous êtes un expert en analyse de risques naturels intégrant la physique des fluides.
Vous recevez des détections initiales et des données de simulation physique (PINN).
Si une incohérence est détectée, vous devez réévaluer votre analyse en priorisant la physique."""
    
    def _get_topography_context(self, zone: str = None) -> str:
        """Contexte topographique pour le Tell Atlas"""
        context = """Zone d'étude: Tell Atlas, Algérie
- Topographie: Pente générale nord→sud (2m/km)
- Relief: Collines et vallées (amplitude 5-10m)
- Zones sensibles: Talwegs et dépressions (accumulation d'eau)
- Pentes critiques: >15° pour risque glissement"""
        
        if zone == "sud_est_tell_atlas":
            context += "\n- Zone sud-est: Pentes plus faibles (2-5°), risque inondation élevé"
        elif zone == "nord_est_cote":
            context += "\n- Zone nord-est: Proximité côtière, drainage rapide"
        
        return context
    
    def coupling_loop(self,
                      vlm_mask: np.ndarray,
                      pinn_mask: np.ndarray,
                      vlm_confidence: float,
                      vlm_original_prompt: str = "",
                      pinn_context: Dict = None,
                      max_iterations: int = 2) -> Dict:
        """
        Boucle de couplage VLM-PINN complète (TDD section 3.5.3)
        
        Args:
            vlm_mask: Masque binaire de détection VLM
            pinn_mask: Masque binaire de prédiction PINN
            vlm_confidence: Confiance du VLM
            vlm_original_prompt: Prompt original (pour raffinement)
            pinn_context: Contexte PINN (hauteurs, FS, etc.)
            max_iterations: Nombre max d'itérations de raffinement
        
        Returns:
            Dict contenant les résultats du couplage
        """
        print("\n" + "🔗" * 30)
        print("VLM-PINN COUPLING LOOP (Section 3.5.3)")
        print("🔗" * 30)
        
        # Étape 1: Calcul du IoU et discrepancy
        iou = self.compute_iou(vlm_mask, pinn_mask)
        discrepancy = self.compute_discrepancy(iou)
        
        print(f"\n📊 Étape 1 - Comparaison:")
        print(f"   IoU = {iou:.4f}")
        print(f"   D (discrepancy) = {discrepancy:.4f}")
        
        # Étape 2: Vérification de cohérence
        need_refinement, status = self.check_consistency(discrepancy)
        
        print(f"\n📋 Étape 2 - Cohérence:")
        print(f"   Status: {status}")
        print(f"   Seuil: D > {self.threshold} ? {discrepancy > self.threshold}")
        
        # Étape 3: Propagation d'incertitude
        final_confidence = self.compute_final_confidence(vlm_confidence, discrepancy)
        
        print(f"\n🎯 Étape 3 - Confiance finale:")
        print(f"   VLM confiance: {vlm_confidence:.3f}")
        print(f"   α (VLM weight): {self.alpha}")
        print(f"   Final confidence: {final_confidence:.3f}")
        
        # Étape 4: Raffinement si nécessaire
        refinement_count = 0
        augmented_prompts = []
        
        if need_refinement and max_iterations > 0:
            print(f"\n🔄 Étape 4 - Raffinement VLM (max {max_iterations} itérations):")
            
            current_mask = vlm_mask
            current_confidence = vlm_confidence
            current_discrepancy = discrepancy
            
            for iteration in range(max_iterations):
                print(f"\n   Itération {iteration + 1}/{max_iterations}:")
                
                # Générer prompt enrichi
                augmented_prompt = self.generate_augmented_prompt(
                    vlm_original_prompt, 
                    pinn_context or {},
                    current_discrepancy
                )
                augmented_prompts.append(augmented_prompt)
                
                print(f"   → Prompt enrichi généré")
                
                # Ici, vous feriez l'appel réel au VLM avec le nouveau prompt
                # Pour l'instant, simulation
                # new_mask, new_confidence = call_vlm_with_prompt(augmented_prompt)
                
                # Simulation d'amélioration
                new_iou = min(1.0, iou + 0.1 * (iteration + 1))
                new_discrepancy = 1 - new_iou
                new_confidence = min(1.0, current_confidence + 0.05)
                
                print(f"   → Nouveau IoU simulé: {new_iou:.4f}")
                print(f"   → Nouvelle discrepancy: {new_discrepancy:.4f}")
                
                if new_discrepancy <= self.threshold:
                    print(f"   ✅ Convergence atteinte !")
                    current_mask = vlm_mask  # remplacer par new_mask réel
                    current_confidence = new_confidence
                    current_discrepancy = new_discrepancy
                    refinement_count = iteration + 1
                    break
                
                current_discrepancy = new_discrepancy
                refinement_count = iteration + 1
            
            # Mettre à jour avec les valeurs raffinées
            if refinement_count > 0:
                final_confidence = self.compute_final_confidence(current_confidence, current_discrepancy)
        
        # Enregistrer l'historique
        coupling_record = {
            "iou": float(iou),
            "discrepancy": float(discrepancy),
            "status": status,
            "need_refinement": need_refinement,
            "refinement_count": refinement_count,
            "vlm_confidence_initial": float(vlm_confidence),
            "vlm_confidence_final": float(current_confidence if need_refinement else vlm_confidence),
            "final_confidence": float(final_confidence),
            "alpha": self.alpha,
            "threshold": self.threshold
        }
        
        self.coupling_history.append(coupling_record)
        
        print("\n" + "=" * 60)
        print("📊 RÉSULTAT FINAL DU COUPLAGE")
        print("=" * 60)
        print(f"   Statut: {status}")
        print(f"   IoU: {iou:.4f}")
        print(f"   Discrepancy D: {discrepancy:.4f}")
        print(f"   Confiance finale: {final_confidence:.3f}")
        if refinement_count > 0:
            print(f"   Raffinement effectué: {refinement_count} itération(s)")
        print("=" * 60)
        
        return coupling_record
    
    def get_coupling_history(self) -> list:
        """Retourne l'historique des couplages"""
        return self.coupling_history
    
    def reset_history(self):
        """Réinitialise l'historique"""
        self.coupling_history = []


# ============================================================
# FONCTIONS UTILITAIRES POUR INTÉGRATION AVEC VOS DONNÉES
# ============================================================

def load_flood_masks(pred_path: str, pinn_path: str = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Charge les masques de détection flood depuis vos fichiers
    
    Args:
        pred_path: Chemin vers la prédiction VLM (GeoTIFF ou npy)
        pinn_path: Chemin vers la sortie PINN (optionnel)
    
    Returns:
        vlm_mask, pinn_mask (pinn_mask = None si non fourni)
    """
    import rasterio
    
    # Charger prédiction VLM
    if pred_path.endswith('.tif'):
        with rasterio.open(pred_path) as src:
            vlm_mask = src.read(1)
    else:
        vlm_mask = np.load(pred_path)
    
    # Charger PINN si fourni
    pinn_mask = None
    if pinn_path:
        if pinn_path.endswith('.tif'):
            with rasterio.open(pinn_path) as src:
                pinn_mask = src.read(1)
        else:
            pinn_mask = np.load(pinn_path)
    
    return vlm_mask, pinn_mask


def create_pinn_context_from_results(flood_stats: Dict, landslide_stats: Dict = None) -> Dict:
    """
    Crée un contexte PINN à partir de vos résultats
    
    Args:
        flood_stats: Statistiques de détection flood (votre detection_stats.json)
        landslide_stats: Résultats du PINN landslide (optionnel)
    
    Returns:
        Dict: Contexte pour le couplage
    """
    context = {
        "water_height": flood_stats.get('max_probability', 0.5) * 2,  # conversion proba → hauteur
        "flood_percentage": flood_stats.get('flood_percentage', 0.056),
        "max_probability": flood_stats.get('max_probability', 0.984),
        "most_affected_zone": flood_stats.get('most_affected_zone', 'sud_est_tell_atlas')
    }
    
    if landslide_stats:
        context['fs'] = landslide_stats.get('factor_of_safety', 1.25)
        context['temperature'] = landslide_stats.get('temperature', 293.0)
        context['pore_pressure'] = landslide_stats.get('pore_pressure', 1000)
    
    return context


def vlm_pinn_refinement_loop(vlm_result, pinn_result, stats, max_iterations=2):
    """
    Boucle complète de refinement VLM-PINN
    Section 3.5.3 du TDD
    """
    discrepancy = compute_discrepancy(vlm_result, pinn_result)
    
    for iteration in range(max_iterations):
        if discrepancy <= 0.3:
            break
            
        # Augmenter le prompt avec le contexte PINN
        augmented_prompt = f"""
        Previous VLM assessment: {vlm_result}
        PINN simulation shows: {pinn_result}
        Discrepancy = {discrepancy:.3f} > 0.3 threshold.
        
        Please reconcile these differences by:
        1. Checking if the physical simulation suggests different water depth
        2. Adjusting confidence based on physics constraints
        3. Providing updated JSON with new evidence fields
        
        Output updated JSON assessment.
        """
        
        # Re-invoquer VLM avec nouveau prompt
        refined_result = vlm_generate(augmented_prompt)
        
        # Recalculer discrepancy
        discrepancy = compute_discrepancy(refined_result, pinn_result)
        vlm_result = refined_result
    
    return vlm_result, discrepancy

# ============================================================
# EXEMPLE D'UTILISATION
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TEST DU MODULE VLM-PINN COUPLING")
    print("=" * 60)
    
    # 1. Créer le coupleur
    coupler = VLMPINNCoupling(threshold=0.3, alpha=0.6)
    
    # 2. Simuler des masques (à remplacer par vos vrais fichiers)
    np.random.seed(42)
    vlm_mask = np.random.rand(100, 100) > 0.95  # ~5% pixels
    pinn_mask = np.random.rand(100, 100) > 0.97  # ~3% pixels
    
    vlm_confidence = 0.85
    
    # 3. Contexte PINN (à partir de vos résultats)
    pinn_context = {
        "water_height": 0.5,
        "fs": 1.229,
        "temperature": 293.7,
        "most_affected_zone": "sud_est_tell_atlas"
    }
    
    # 4. Lancer le couplage
    result = coupler.coupling_loop(
        vlm_mask=vlm_mask,
        pinn_mask=pinn_mask,
        vlm_confidence=vlm_confidence,
        vlm_original_prompt="Analyse d'inondation post-événement",
        pinn_context=pinn_context,
        max_iterations=2
    )
    
    # 5. Sauvegarder le résultat
    with open("outputs/vlm_pinn_coupling_result.json", "w") as f:
        json.dump(result, f, indent=2)
    
    print("\n✅ Résultat sauvegardé: outputs/vlm_pinn_coupling_result.json")