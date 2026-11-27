"""
sitrep_generator.py
Génération de SITREPs structurés format Risk MAP
Aligné avec le project summary § "Structured GIS-ready situation outputs"
"""
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np


class SITREPGenerator:
    """
    Générateur de Situation Reports structurés.
    """
    
    def __init__(self, event_name: str = "MHIA-Algiers"):
        self.event_name = event_name
        self.timestamp = datetime.now().isoformat()
    
    def generate(
        self,
        flood_stats: Dict,
        ls_stats: Dict,
        flood_zones: List[Dict],
        ls_zones: List[Dict],
        wc_stats: Optional[Dict] = None,
        impact_stats: Optional[Dict] = None,
        pinn_flood: Optional[Dict] = None,
        pinn_land: Optional[Dict] = None,
        disambig_stats: Optional[Dict] = None,
    ) -> Dict:
        """
        Génère un rapport complet au format Risk MAP.
        
        Returns:
            Dictionnaire structuré du SITREP
        """
        report = {
            "metadata": {
                "event_name": self.event_name,
                "timestamp": self.timestamp,
                "version": "1.0",
                "generated_by": "MHIA-VLM"
            },
            "summary": self._generate_summary(flood_stats, ls_stats),
            "hazards": self._generate_hazards(flood_stats, ls_stats, disambig_stats),
            "priority_zones": self._generate_priority_zones(flood_zones, ls_zones),
            "exposure": self._generate_exposure(impact_stats, wc_stats),
            "physics": self._generate_physics(pinn_flood, pinn_land),
            "recommendations": self._generate_recommendations(flood_stats, ls_stats, disambig_stats),
            "confidence": self._generate_confidence(flood_stats, ls_stats, disambig_stats),
        }
        
        return report
    
    def _generate_summary(self, flood_stats: Dict, ls_stats: Dict) -> Dict:
        """Résumé des impacts"""
        return {
            "flood_detected": flood_stats.get("flooded_pixels", 0) > 100,
            "landslide_detected": ls_stats.get("landslide_pixels", 0) > 50,
            "flood_area_km2": flood_stats.get("affected_area_km2", 0),
            "flood_percentage": flood_stats.get("flood_percentage", 0),
            "landslide_pixels": ls_stats.get("landslide_pixels", 0),
            "event_type": self._determine_event_type(flood_stats, ls_stats),
            "severity": self._determine_severity(flood_stats, ls_stats),
        }
    
    def _determine_event_type(self, flood_stats: Dict, ls_stats: Dict) -> str:
        """Détermine le type d'événement"""
        flood_px = flood_stats.get("flooded_pixels", 0)
        ls_px = ls_stats.get("landslide_pixels", 0)
        
        if flood_px > 1000 and ls_px > 50:
            return "compound_flood_landslide"
        elif flood_px > 1000:
            return "flash_flood"
        elif ls_px > 50:
            return "landslide"
        else:
            return "minor_events"
    
    def _determine_severity(self, flood_stats: Dict, ls_stats: Dict) -> str:
        """Détermine la sévérité"""
        flood_pct = flood_stats.get("flood_percentage", 0)
        ls_px = ls_stats.get("landslide_pixels", 0)
        
        if flood_pct > 15 or ls_px > 500:
            return "critical"
        elif flood_pct > 5 or ls_px > 100:
            return "high"
        elif flood_pct > 1 or ls_px > 20:
            return "medium"
        else:
            return "low"
    
    def _generate_hazards(self, flood_stats: Dict, ls_stats: Dict, disambig_stats: Dict) -> List[Dict]:
        """Génère la liste des aléas détectés"""
        hazards = []
        
        # Flood
        if flood_stats.get("flooded_pixels", 0) > 100:
            hazards.append({
                "type": "flood",
                "pixels": flood_stats.get("flooded_pixels", 0),
                "area_km2": flood_stats.get("affected_area_km2", 0),
                "max_probability": flood_stats.get("max_probability", 0),
                "confidence": self._get_confidence(flood_stats.get("max_probability", 0), threshold=0.7),
                "evidence": [
                    f"Flood detector: {flood_stats.get('flooded_pixels', 0):,} pixels above threshold, "
                    f"maximum probability {flood_stats.get('max_probability', 0):.3f}"
                ]
            })
        
        # Landslide
        if ls_stats.get("landslide_pixels", 0) > 20:
            hazards.append({
                "type": "landslide",
                "pixels": ls_stats.get("landslide_pixels", 0),
                "max_probability": ls_stats.get("max_probability", 0),
                "confidence": self._get_confidence(ls_stats.get("max_probability", 0), threshold=0.6),
                "evidence": [
                    f"Landslide detector: {ls_stats.get('landslide_pixels', 0):,} pixels above threshold, "
                    f"maximum probability {ls_stats.get('max_probability', 0):.3f}"
                ]
            })
        
        return hazards
    
    def _get_confidence(self, prob: float, threshold: float = 0.7) -> str:
        """Convertit une probabilité en niveau de confiance"""
        if prob > threshold:
            return "high"
        elif prob > threshold * 0.7:
            return "medium"
        else:
            return "low"
    
    def _generate_priority_zones(self, flood_zones: List[Dict], ls_zones: List[Dict]) -> List[Dict]:
        """Génère la liste des zones prioritaires"""
        zones = []
        
        for z in flood_zones[:5]:
            zones.append({
                "rank": len(zones) + 1,
                "type": "flood",
                "location": z.get("address", "Unknown"),
                "lat": z.get("centroid_lat"),
                "lon": z.get("centroid_lon"),
                "pixels": z.get("pixels", 0),
                "probability": z.get("prob_mean", 0.5),
                "action": "Verify flooded roads and drainage on site"
            })
        
        for z in ls_zones[:3]:
            zones.append({
                "rank": len(zones) + 1,
                "type": "landslide",
                "location": z.get("address", "Unknown"),
                "lat": z.get("centroid_lat"),
                "lon": z.get("centroid_lon"),
                "pixels": z.get("pixels", 0),
                "probability": z.get("prob_mean", 0.5),
                "action": "Inspect slope stability on site"
            })
        
        return zones
    
    def _generate_exposure(self, impact_stats: Optional[Dict], wc_stats: Optional[Dict]) -> Dict:
        """Génère les statistiques d'exposition"""
        if impact_stats:
            summary = impact_stats.get("summary", {})
            return {
                "urban_exposure_km2": summary.get("urban_exposure_km2", 0),
                "urban_flood_km2": summary.get("urban_flood_km2", 0),
                "urban_ls_km2": summary.get("urban_ls_km2", 0),
                "affected_classes": impact_stats.get("flood", {}).get("by_class", {}),
                "ls_affected_classes": impact_stats.get("landslide", {}).get("by_class", {}),
            }
        elif wc_stats:
            return {
                "land_cover_summary": wc_stats,
                "urban_exposure_km2": wc_stats.get("Built-up", {}).get("pixels", 0) * 0.0001,
            }
        return {"note": "WorldCover data not available"}
    
    def _generate_physics(self, pinn_flood: Optional[Dict], pinn_land: Optional[Dict]) -> Dict:
        """Génère les résultats des PINN"""
        return {
            "flood": {
                "h_max_m": pinn_flood.get("max_height_m", None) if pinn_flood else None,
                "velocity_max_ms": pinn_flood.get("max_velocity_ms", None) if pinn_flood else None,
                "peak_time_min": pinn_flood.get("t_peak_min", None) if pinn_flood else None,
            } if pinn_flood else {"available": False},
            "landslide": {
                "fs": pinn_land.get("fs", None) if pinn_land else None,
                "pore_pressure_kpa": pinn_land.get("pore_pressure_kpa", None) if pinn_land else None,
                "stability": pinn_land.get("stability", None) if pinn_land else None,
            } if pinn_land else {"available": False},
        }
    
    def _generate_recommendations(self, flood_stats: Dict, ls_stats: Dict, disambig_stats: Dict) -> List[str]:
        """Génère les recommandations"""
        recommendations = []
        
        # Recommandations générales
        recommendations.append("Prioritize zones with high confidence and urban exposure")
        recommendations.append("Use SAR data for cloud-covered areas")
        
        # Recommandations spécifiques
        if flood_stats.get("flooded_pixels", 0) > 1000:
            recommendations.append("Deploy flood response teams to affected areas")
            recommendations.append("Monitor water levels in low-lying zones")
        
        if ls_stats.get("landslide_pixels", 0) > 50:
            recommendations.append("Deploy geotechnical teams to landslide zones")
            recommendations.append("Inspect building stability in affected neighborhoods")
        
        # Disambiguation
        if disambig_stats:
            final = disambig_stats.get("final", {})
            if final.get("event_type") == "compound_flood_landslide":
                recommendations.append("Compound event detected: coordinate flood and landslide response")
        
        return recommendations
    
    def _generate_confidence(self, flood_stats: Dict, ls_stats: Dict, disambig_stats: Dict) -> Dict:
        """Génère les niveaux de confiance"""
        return {
            "flood_detection": self._get_confidence(flood_stats.get("max_probability", 0), threshold=0.7),
            "landslide_detection": self._get_confidence(ls_stats.get("max_probability", 0), threshold=0.6),
            "data_quality": "good" if flood_stats else "limited",
            "disambiguation": "high" if disambig_stats else "low",
        }
    
    def to_json(self, report: Dict, filepath: str = None) -> str:
        """Exporte le rapport en JSON"""
        json_str = json.dumps(report, indent=2, ensure_ascii=False)
        
        if filepath:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(json_str)
        
        return json_str
    
    def to_markdown(self, report: Dict) -> str:
        """Exporte le rapport en Markdown (format lisible)"""
        md = [
            f"# SITREP: {report['metadata']['event_name']}",
            f"*Generated: {report['metadata']['timestamp']}*",
            "",
            "## SUMMARY",
            f"- **Event type**: {report['summary']['event_type']}",
            f"- **Severity**: {report['summary']['severity']}",
            f"- **Flood area**: {report['summary']['flood_area_km2']} km²",
            f"- **Landslide pixels**: {report['summary']['landslide_pixels']:,}",
            "",
            "## HAZARDS",
        ]
        
        for hazard in report['hazards']:
            md.append(f"- **{hazard['type'].upper()}**: {hazard['pixels']:,} pixels, confidence {hazard['confidence']}")
        
        md.extend([
            "",
            "## PRIORITY ZONES",
        ])
        
        for z in report['priority_zones'][:5]:
            md.append(f"- #{z['rank']} {z['type'].upper()}: {z['location']} (lat={z['lat']:.4f}, lon={z['lon']:.4f}) → {z['action']}")
        
        md.extend([
            "",
            "## RECOMMENDATIONS",
        ])
        
        for r in report['recommendations']:
            md.append(f"- {r}")
        
        md.extend([
            "",
            "## CONFIDENCE",
            f"- Flood: {report['confidence']['flood_detection']}",
            f"- Landslide: {report['confidence']['landslide_detection']}",
            f"- Data quality: {report['confidence']['data_quality']}",
        ])
        
        return "\n".join(md)
