"""
Intégration du couplage VLM-PINN avec les données Algiers
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import json
import rasterio
from src.coupling.vlm_pinn_coupling import VLMPINNCoupling, create_pinn_context_from_results


def load_algiers_data():
    """Charge les données Algiers"""
    
    # Charger le masque de détection flood (de votre inférence)
    flood_mask_path = "outputs/algiers/algiers_flood_mask.tif"
    
    with rasterio.open(flood_mask_path) as src:
        flood_mask = src.read(1)
    
    # Charger les statistiques
    with open("outputs/algiers/detection_stats.json", "r") as f:
        flood_stats = json.load(f)
    
    # Résultats PINN landslide (de votre entraînement)
    landslide_stats = {
        "factor_of_safety": 1.229,
        "temperature": 293.7,
        "pore_pressure": 1000,
        "convergence_loss": 2711
    }
    
    return flood_mask, flood_stats, landslide_stats


def create_synthetic_pinn_mask(flood_mask, flood_stats):
    """
    Crée un masque PINN synthétique basé sur la topographie
    (Simule la sortie du PINN Shallow Water)
    """
    # Dans la réalité, ce serait la sortie du PINN
    # Pour l'exemple, on crée un masque légèrement différent
    
    H, W = flood_mask.shape
    y_coords = np.linspace(-1, 1, H)[:, np.newaxis]
    x_coords = np.linspace(-1, 1, W)[np.newaxis, :]
    
    # Topographie synthétique (pente + relief)
    topo = 0.5 * (1 + y_coords) + 0.3 * np.sin(3 * x_coords) * np.cos(2 * y_coords)
    topo = (topo - topo.min()) / (topo.max() - topo.min())
    
    # Probabilité PINN basée sur topographie (les zones basses sont plus probables)
    pinn_prob = 1 - topo
    
    # Seuil pour masque binaire
    flood_pct = flood_stats['flood_percentage'] / 100
    threshold = np.percentile(pinn_prob, 100 * (1 - flood_pct))
    pinn_mask = (pinn_prob > threshold).astype(np.uint8)
    
    return pinn_mask


if __name__ == "__main__":
    print("=" * 60)
    print("🔗 VLM-PINN Coupling - Application Algiers")
    print("=" * 60)
    
    # 1. Charger les données
    flood_mask, flood_stats, landslide_stats = load_algiers_data()
    
    print(f"\n📊 Données chargées:")
    print(f"   Taille masque flood: {flood_mask.shape}")
    print(f"   Pixels inondés: {flood_stats['flooded_pixels']:,}")
    print(f"   Surface inondée: {flood_stats['flood_percentage']:.4f}%")
    print(f"   Zone + touchée: {flood_stats['most_affected_zone']}")
    
    # 2. Créer masque PINN (dans la réalité, sortie du PINN Shallow Water)
    pinn_mask = create_synthetic_pinn_mask(flood_mask, flood_stats)
    
    print(f"\n🌊 Masque PINN généré:")
    print(f"   Pixels: {pinn_mask.sum():,}")
    print(f"   Surface: {pinn_mask.mean()*100:.4f}%")
    
    # 3. Créer le contexte PINN
    pinn_context = create_pinn_context_from_results(flood_stats, landslide_stats)
    
    print(f"\n🔬 Contexte PINN:")
    print(f"   Hauteur d'eau estimée: {pinn_context.get('water_height', 0):.2f}m")
    print(f"   FS landslide: {pinn_context.get('fs', 'N/A')}")
    
    # 4. Initialiser le coupleur
    coupler = VLMPINNCoupling(threshold=0.3, alpha=0.6)
    
    # 5. Lancer le couplage
    vlm_confidence = flood_stats['max_probability']
    
    result = coupler.coupling_loop(
        vlm_mask=flood_mask,
        pinn_mask=pinn_mask,
        vlm_confidence=vlm_confidence,
        vlm_original_prompt="Analyse d'inondation post-événement - Algiers octobre 2021",
        pinn_context=pinn_context,
        max_iterations=2
    )
    
    # 6. Sauvegarder le résultat
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/vlm_pinn_coupling_result.json", "w") as f:
        json.dump(result, f, indent=2)
    
    print("\n✅ Résultat sauvegardé: outputs/vlm_pinn_coupling_result.json")
    
    # 7. Interprétation finale
    print("\n" + "=" * 60)
    print("📋 INTERPRÉTATION FINALE")
    print("=" * 60)
    
    if result['status'] == "COHÉRENT":
        print("✅ Les détections VLM et PINN sont cohérentes.")
        print("   → La confiance finale est maintenue.")
    else:
        print("⚠️ Incohérence détectée entre VLM et PINN.")
        print(f"   → Discrepancy D = {result['discrepancy']:.3f} > seuil {coupler.threshold}")
        print("   → Un raffinement VLM serait nécessaire.")
    
    print(f"\n🎯 Confiance finale: {result['final_confidence']:.3f}")
    print("=" * 60)