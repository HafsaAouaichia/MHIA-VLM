"""
auto_modality_switch.py
Détection automatique du mode SAR-Only basée sur l'analyse complète des métadonnées Sentinel-2
"""
import os
import numpy as np
import rasterio
from datetime import datetime
from typing import Tuple, Dict, Optional


class Sentinel2MetadataAnalyzer:
    """
    Analyseur professionnel des métadonnées Sentinel-2
    Détecte automatiquement les conditions justifiant le mode SAR-Only
    """
    
    # Classes de nuages dans SCL (Scene Classification Layer)
    CLOUD_CLASSES = {
        8: "cloud_medium",
        9: "cloud_high",
        10: "cirrus"
    }
    
    def __init__(self, s2_path: str):
        self.s2_path = s2_path
        self.metadata = {}
        self.scl_band = None
        
    def analyze(self) -> Dict:
        """Analyse complète et retourne les résultats"""
        results = {
            "mode": "FULL",
            "confidence_penalty": 1.0,
            "cloud_cover": 0.0,
            "reasons": [],
            "reliability": 1.0,
            "details": {}
        }
        
        # 1. Vérification de la disponibilité des données
        if not self._check_data_availability():
            results["mode"] = "SAR_ONLY"
            results["confidence_penalty"] = 0.6
            results["reasons"].append("Données optiques indisponibles")
            results["reliability"] = 1.0
            return results
        
        # 2. Analyse des nuages via SCL
        cloud_results = self._analyze_clouds_scl()
        if cloud_results:
            results["cloud_cover"] = cloud_results["percentage"]
            results["details"]["cloud_analysis"] = cloud_results
            
            if cloud_results["percentage"] > 70:
                results["mode"] = "SAR_ONLY"
                results["confidence_penalty"] = 0.7
                results["reasons"].append(f"Très nuageux ({cloud_results['percentage']:.1f}%)")
            elif cloud_results["percentage"] > 50:
                results["mode"] = "SAR_ONLY"
                results["confidence_penalty"] = 0.8
                results["reasons"].append(f"Nuageux ({cloud_results['percentage']:.1f}%)")
            elif cloud_results["percentage"] > 30:
                results["confidence_penalty"] = 0.9
                results["reasons"].append(f"Partiellement nuageux ({cloud_results['percentage']:.1f}%)")
        
        # 3. Détection de la nuit
        night_results = self._detect_night()
        if night_results.get("is_night", False):
            results["mode"] = "SAR_ONLY"
            results["confidence_penalty"] = 0.7
            results["reasons"].append(f"Acquisition nocturne")
        
        # Limiter la pénalité minimale
        results["confidence_penalty"] = max(results["confidence_penalty"], 0.5)
        
        return results
    
    def _check_data_availability(self) -> bool:
        """Vérifie si les données optiques sont disponibles et valides"""
        if not self.s2_path or not os.path.exists(self.s2_path):
            return False
        
        try:
            with rasterio.open(self.s2_path) as src:
                for i in range(1, min(4, src.count + 1)):
                    data = src.read(i)
                    if data is None or data.size == 0:
                        return False
                    if np.all(data == 0) or np.all(data == data[0,0]):
                        return False
            return True
        except Exception:
            return False
    
    def _analyze_clouds_scl(self) -> Optional[Dict]:
        """Analyse des nuages via la bande SCL"""
        try:
            with rasterio.open(self.s2_path) as src:
                # La bande SCL n'est utilisee que si le fichier la declare explicitement
                # (description de bande contenant "SCL"). Sinon : nuages inconnus -> None.
                scl = None
                for i, d in enumerate(src.descriptions or [], start=1):
                    if d and "SCL" in d.upper():
                        scl = src.read(i)
                        break
                if scl is None:
                    return None

            # Compter les pixels nuageux
            cloud_mask = np.isin(scl, list(self.CLOUD_CLASSES.keys()))
            cloud_percentage = (cloud_mask.sum() / scl.size) * 100
            
            return {
                "method": "SCL",
                "percentage": cloud_percentage
            }
            
        except Exception:
            return None
    
    def _detect_night(self) -> Dict:
        """Détecte si l'acquisition a eu lieu de nuit"""
        try:
            with rasterio.open(self.s2_path) as src:
                # Méthode 1: chercher l'angle solaire dans les métadonnées
                tags = src.tags()
                sun_zenith = None
                for key in tags:
                    if 'sun_zenith' in key.lower():
                        try:
                            sun_zenith = float(tags[key])
                            break
                        except:
                            pass
                
                if sun_zenith is not None:
                    return {
                        "is_night": sun_zenith > 90,
                        "sun_zenith": sun_zenith,
                        "method": "sun_zenith"
                    }
                
                return {"is_night": False, "method": "unknown"}

        except Exception:
            return {"is_night": False, "method": "unknown"}


class AutoModalityController:
    """Contrôleur automatique du mode SAR-Only"""
    
    def __init__(self):
        self.last_analysis = None
        
    def get_modality(self, s2_path: str) -> Tuple[str, float, Dict]:
        analyzer = Sentinel2MetadataAnalyzer(s2_path)
        results = analyzer.analyze()
        self.last_analysis = results
        return results["mode"], results["confidence_penalty"], results
    
    def adapt_ensemble_weights(self, cloud_cover: float) -> Tuple[float, float]:
        if cloud_cover > 70:
            return 0.2, 0.8
        elif cloud_cover > 50:
            return 0.3, 0.7
        elif cloud_cover > 30:
            return 0.5, 0.5
        else:
            return 0.7, 0.3


def get_auto_modality(s2_path: str) -> Tuple[str, float, float]:
    """
    Interface simple pour l'application
    
    Returns:
        mode: "FULL" ou "SAR_ONLY"
        penalty: pénalité de confiance
        cloud_cover: pourcentage de nuages estimé
    """
    controller = AutoModalityController()
    mode, penalty, metadata = controller.get_modality(s2_path)
    cloud_cover = metadata.get("cloud_cover", 0)
    return mode, penalty, cloud_cover


if __name__ == "__main__":
    # Test rapide
    test_path = "data/MHIA_Algiers/algiers_s2_post.tif"
    if os.path.exists(test_path):
        mode, penalty, cloud = get_auto_modality(test_path)
        print(f"Mode: {mode}, Pénalité: {penalty}, Nuages: {cloud:.1f}%")
