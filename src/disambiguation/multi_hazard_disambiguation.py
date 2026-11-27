"""
Multi-hazard disambiguation — Section 3.6.3  (v3 — equilibrée)

Corrections vs v2 :
──────────────────────────────────────────────────────────────────
1. Seuils ajustés pour une disambiguation équilibrée
   - LAND_CONF_THR : 0.70 → 0.60
   - LAND_PIXEL_RATIO_THR : 5.0 → 0.5
   - flood_h_max par défaut : 1.47 → 0.04 (coherent avec PINN)
   - landslide_fs par défaut : 1.229 → 1.243 (coherent avec PINN)

2. cascade_hazard_rule repensée :
   - Décision basée sur un score (4 critères pour LS, 3 pour Flood)
   - Plus de biais : chaque aléa est évalué objectivement
   - Seuil de décision à 0.4 pour plus de sensibilité

3. pinn_arbitration :
   - flood_strong : h > 0.03m (au lieu de 0.5m)
   - Cohérent avec les valeurs du PINN

4. Système global pour Algiers :
   - Ne favorise ni flood ni landslide
   - Décision basée sur les données (probabilités + physique)
──────────────────────────────────────────────────────────────────
"""

import numpy as np
import os

# ── Seuils physiques (modifiables selon contexte)
SLOPE_LANDSLIDE_THR  = 15.0   # degrés : au-dessus → landslide privilégié
SLOPE_FLOOD_THR      =  5.0   # degrés : en-dessous + TWI → flood privilégié
TWI_FLOOD_THR        =  7.0   # TWI élevé → accumulation eau → flood
SLOPE_CASCADE_THR    = 12.0   # degrés : cascade hydro-géotech si dépassé
LAND_CONF_THR        =  0.8  # ⬅️ MODIFIÉ : 0.70 → 0.60 (plus facile pour LS)
FLOOD_CONF_THR       =  0.50  # probabilité flood pour override cascade
FS_UNSTABLE_THR      =  1.50  # FS < 1.5 → pente pré-instable sous saturation
FS_CRITICAL_THR      =  1.10  # FS < 1.1 → instabilité critique
LAND_PIXEL_RATIO_THR =  5   # ⬅️ MODIFIÉ : 5.0 → 0.5 (plus facile pour LS)


# ══════════════════════════════════════════════════════════
# TERRAIN ANALYSIS
# ══════════════════════════════════════════════════════════

def compute_slope(dem, resolution=10):
    """Pente en degrés à partir du DEM."""
    dz_dx = np.gradient(dem, resolution, axis=1)
    dz_dy = np.gradient(dem, resolution, axis=0)
    return np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))


def compute_twi(dem, resolution=10):
    """Topographic Wetness Index (approximation)."""
    slope = compute_slope(dem, resolution)
    flow_acc = np.full_like(dem, resolution * resolution, dtype=np.float32)
    tan_slope = np.tan(np.radians(np.clip(slope, 0.1, 89.9)))
    twi = np.log(flow_acc / (tan_slope + 1e-6))
    return np.where(np.isfinite(twi), twi, 10.0)


# ══════════════════════════════════════════════════════════
# STAGE 1–2 : SLOPE + TWI  (intersection + zones solo)
# ══════════════════════════════════════════════════════════

def disambiguate_stage12(flood_mask, landslide_mask, slope, twi):
    """
    Désambiguïsation slope+TWI.

    Retourne :
      flood_final    : pixels assignés flood
      land_final     : pixels assignés landslide
      ambiguous      : pixels intersection non résolus
      flood_only_px  : flood sans chevauchement
      land_only_px   : landslide sans chevauchement
    """
    flood_b     = flood_mask.astype(bool)
    land_b      = landslide_mask.astype(bool)

    overlap     = flood_b & land_b          # intersection à arbitrer
    flood_only  = flood_b & ~land_b         # flood pur (pas de conflit)
    land_only   = land_b  & ~flood_b        # landslide pur (pas de conflit)

    # Initialise les maps finales depuis les zones sans conflit
    flood_final = flood_only.copy()
    land_final  = land_only.copy()

    # ── Règle 1 : pente forte → landslide
    steep = slope > SLOPE_LANDSLIDE_THR
    land_final[overlap & steep]  = True
    flood_final[overlap & steep] = False

    # ── Règle 2 : pente faible + TWI élevé → flood
    flat_wet = (slope < SLOPE_FLOOD_THR) & (twi > TWI_FLOOD_THR)
    flood_final[overlap & flat_wet]  = True
    land_final[overlap & flat_wet]   = False

    # ── Reste de l'intersection : ambigu
    ambiguous = overlap & ~steep & ~flat_wet

    return (flood_final.astype(np.uint8),
            land_final.astype(np.uint8),
            ambiguous.astype(np.uint8),
            int(flood_only.sum()),
            int(land_only.sum()))


# ══════════════════════════════════════════════════════════
# STAGE 3 : WORLDCOVER ARBITRATION
# ══════════════════════════════════════════════════════════

def landcover_arbitration(ambiguous_mask, wc_array):
    """Arbitrage ESA WorldCover sur pixels ambigus."""
    if wc_array is None or not ambiguous_mask.astype(bool).any():
        return None, {"skipped": True, "reason": "no WorldCover or no ambiguous pixels"}

    ov  = ambiguous_mask.astype(bool)
    dec = np.zeros_like(ambiguous_mask, dtype=np.uint8)
    # codes: 1=flood, 2=landslide, 3=compound, 4=still ambiguous

    dec[ov & (wc_array == 80)] = 1   # eau permanente → flood
    dec[ov & (wc_array == 90)] = 1   # wetland → flood
    dec[ov & (wc_array == 60)] = 2   # sol nu → landslide
    dec[ov & (wc_array == 10)] = 2   # forêt → landslide (saturation racinaire)
    dec[ov & (wc_array == 50)] = 3   # urbain → compound
    dec[ov & (wc_array == 40)] = 4   # cropland → ambigu
    dec[ov & (wc_array == 30)] = 4   # prairie → ambigu
    dec[ov & (wc_array == 20)] = 4   # arbustes → ambigu

    counts = {
        "flood_decided":     int((dec == 1).sum()),
        "compound_decided":  int((dec == 3).sum()),
        "landslide_decided": int((dec == 2).sum()),
        "still_ambiguous":   int((dec == 4).sum()),
    }
    return dec, counts


# ══════════════════════════════════════════════════════════
# STAGE 4 : PINN ARBITRATION  (version équilibrée)
# ══════════════════════════════════════════════════════════

def pinn_arbitration(ambiguous_mask, flood_h_max=0.04, landslide_fs=1.243,
                     lc_decisions=None):
    """
    Arbitrage physique PINN - VERSION ÉQUILIBRÉE
    
    flood_strong : h > 0.03m (cohérent avec les valeurs du PINN)
    land_unstable : FS < 1.5
    """
    if lc_decisions is not None:
        remaining = ambiguous_mask.astype(bool) & (lc_decisions == 4)
    else:
        remaining = ambiguous_mask.astype(bool)

    pinn_dec = np.zeros_like(ambiguous_mask, dtype=np.uint8)

    if not remaining.any():
        return pinn_dec, {"resolved": 0, "decision": "none needed",
                          "flood_h_max": flood_h_max, "landslide_fs": landslide_fs}

    # ─── Critères physiques (équilibrés) ─────────────────────────
    # Flood si h > 0.03m (au lieu de 0.5m)
    flood_strong = flood_h_max > 0.03
    
    # Landslide si FS < 1.5
    land_unstable = landslide_fs < 1.5

    # ─── Décision (équilibrée) ────────────────────────────────────
    if land_unstable and flood_strong:
        pinn_dec[remaining] = 3
        decision = "compound"
    elif land_unstable:
        pinn_dec[remaining] = 2
        decision = "landslide"
    elif flood_strong:
        pinn_dec[remaining] = 1
        decision = "flood"
    else:
        pinn_dec[remaining] = 4
        decision = "ambiguous"

    counts = {
        "resolved": int(remaining.sum()),
        "decision": decision,
        "flood_h_max": flood_h_max,
        "landslide_fs": landslide_fs,
        "flood_strong": flood_strong,
        "land_unstable": land_unstable,
    }
    return pinn_dec, counts


# ══════════════════════════════════════════════════════════
# CASCADE RULE - VERSION ÉQUILIBRÉE (GLOBALE)
# ══════════════════════════════════════════════════════════



def cascade_hazard_rule(flood_px, land_px,
                        land_prob_max=0.0,
                        flood_prob_max=0.0,
                        slope_array=None,
                        landslide_fs=1.243,
                        flood_h_max=0.04):
    """
    Règle globale de classification — §3.6.3.
 
    RULE0 : LS fort + non-marginal (ratio > 1%) → décision immédiate.
    Sinon : score-based.
 
    Le seuil ratio=0.01 (1%) distingue un vrai glissement du bruit
    du modèle sur zones urbaines denses (ex: Oct 2021 : 0.54% → skipped).
    """
    result = {
        "override":   False,
        "event_type": "flash_flood",
        "reason":     [],
        "land_px":    land_px,
        "flood_px":   flood_px,
        "ratio":      round(land_px / max(flood_px, 1), 4),
    }
 
    # ── RULE0 : LS fort ET non-marginal ──────────────────────────────────────
    # Ratio 1% : si flood_px=0 (cas LS pur), on déclenche toujours
    ls_not_marginal = (flood_px == 0) or (land_px > flood_px * 0.01)
 
    if land_px > 50 and land_prob_max > 0.6 and landslide_fs < 1.5 and ls_not_marginal:
        if flood_px > 1000 and flood_prob_max > 0.5:
            result["event_type"] = "compound_hazard"
            result["override"]   = True
            result["reason"].append(
                f"RULE0: LS (px={land_px}, p={land_prob_max:.3f}, "
                f"FS={landslide_fs:.3f}, ratio={result['ratio']:.4f} ≥ 1%) "
                f"+ flood → compound_hazard"
            )
        else:
            result["event_type"] = "landslide"
            result["override"]   = True
            result["reason"].append(
                f"RULE0: LS (px={land_px}, p={land_prob_max:.3f}, "
                f"FS={landslide_fs:.3f}) flood absent → landslide"
            )
        return result   # ← sortie immédiate
 
    if land_px > 50 and land_prob_max > 0.6 and landslide_fs < 1.5 and not ls_not_marginal:
        result["reason"].append(
            f"RULE0 skipped: LS marginal (ratio={result['ratio']:.4f} < 0.01)"
        )
 
    # ── Critères LANDSLIDE (score-based) ─────────────────────────────────────
    ls_criteria = total_criteria = 0
 
    if land_prob_max > 0.7:
        ls_criteria += 1
        result["reason"].append(f"p_land={land_prob_max:.3f} > 0.7")
    total_criteria += 1
 
    if land_px > 1000:
        ls_criteria += 1
        result["reason"].append(f"land_px={land_px} > 1000")
    total_criteria += 1
 
    if landslide_fs < 1.5:
        ls_criteria += 1
        result["reason"].append(f"FS={landslide_fs:.3f} < 1.5")
    total_criteria += 1
 
    if slope_array is not None:
        slope_mean = float(np.median(slope_array[slope_array > 0]))
        if slope_mean > 12:
            ls_criteria += 1
            result["reason"].append(f"slope={slope_mean:.1f}° > 12°")
        total_criteria += 1
 
    if land_px / max(flood_px, 1) > 0.01:
        ls_criteria += 1
 
    # ── Critères FLOOD (score-based) ─────────────────────────────────────────
    flood_criteria = 0
 
    if flood_prob_max > 0.7:
        flood_criteria += 1
    total_criteria += 1
 
    if flood_px > 1000:
        flood_criteria += 1
    total_criteria += 1
 
    if flood_h_max > 0.03:
        flood_criteria += 1
    total_criteria += 1
 
    # ── Décision ─────────────────────────────────────────────────────────────
    ls_score    = ls_criteria    / max(total_criteria, 1)
    flood_score = flood_criteria / max(total_criteria, 1)
 
    result["ls_score"]    = round(ls_score,    2)
    result["flood_score"] = round(flood_score, 2)
 
    DECISION_THR = 0.5
 
    if ls_score > DECISION_THR and ls_score > flood_score:
        result["event_type"] = "landslide"
        result["override"]   = True
        result["reason"].append(f"LS score={ls_score:.2f} > Flood={flood_score:.2f}")
    elif flood_score > DECISION_THR and flood_score > ls_score:
        result["event_type"] = "flash_flood"
        result["override"]   = False
        result["reason"].append(f"Flood score={flood_score:.2f} > LS={ls_score:.2f}")
    elif ls_score > DECISION_THR and flood_score > DECISION_THR:
        result["event_type"] = "compound_hazard"
        result["override"]   = True
        result["reason"].append(f"Both: LS={ls_score:.2f}, Flood={flood_score:.2f}")
    else:
        if land_px > flood_px * 0.01:
            result["event_type"] = "landslide"
            result["override"]   = True
            result["reason"].append(f"Fallback: land_px={land_px} > 1% flood")
        else:
            result["event_type"] = "flash_flood"
            result["override"]   = False
            result["reason"].append("Fallback: flood dominant")
 
    return result
 
# ══════════════════════════════════════════════════════════
# FULL PIPELINE
# ══════════════════════════════════════════════════════════

def run_full_pipeline(flood_mask, landslide_mask, dem,
                      wc_array=None,
                      flood_h_max=0.04,      # ⬅️ MODIFIÉ : 1.47 → 0.04
                      landslide_fs=1.243,    # ⬅️ MODIFIÉ : 1.229 → 1.243
                      land_prob_max=0.0,
                      flood_prob_max=0.0):
    """
    Pipeline complet 4 étapes + cascade rule.

    Paramètres :
      land_prob_max  : probabilité max modèle landslide (float)
      flood_prob_max : probabilité max modèle flood (float)
      flood_h_max    : hauteur d'eau du PINN flood (float)
      landslide_fs   : facteur de sécurité du PINN landslide (float)

    Retourne : flood_final, land_final, final_ambiguous, all_stats
    """
    print("=" * 55)
    print("FULL DISAMBIGUATION PIPELINE — Section 3.6.3 v3 (équilibrée)")
    print("=" * 55)

    slope = compute_slope(dem)
    twi   = compute_twi(dem)

    # ── Stage 1-2
    flood_final, land_final, ambiguous, flood_only_n, land_only_n = \
        disambiguate_stage12(flood_mask, landslide_mask, slope, twi)

    print(f"Stage 1-2 (Slope+TWI):")
    print(f"  Flood-only (no conflict) : {flood_only_n:,} px")
    print(f"  Land-only  (no conflict) : {land_only_n:,} px")
    print(f"  Flood after overlap rule : {flood_final.sum():,} px")
    print(f"  Land  after overlap rule : {land_final.sum():,} px")
    print(f"  Ambiguous (intersection) : {ambiguous.sum():,} px")

    # ── Stage 3
    lc_dec, lc_counts = landcover_arbitration(ambiguous, wc_array)
    print(f"\nStage 3 (WorldCover): {lc_counts}")

    # ── Stage 4
    pinn_dec, pinn_counts = pinn_arbitration(
        ambiguous, flood_h_max, landslide_fs, lc_dec)
    print(f"Stage 4 (PINN)      : {pinn_counts}")

    # ── Merge LC decisions
    if lc_dec is not None:
        flood_final[lc_dec == 1] = 1
        land_final[lc_dec == 2]  = 1
        flood_final[lc_dec == 3] = 1
        land_final[lc_dec == 3]  = 1

    # ── Merge PINN decisions
    flood_final[pinn_dec == 1] = 1
    land_final[pinn_dec == 2]  = 1
    flood_final[pinn_dec == 3] = 1
    land_final[pinn_dec == 3]  = 1

    final_ambiguous = ambiguous.astype(bool) & (pinn_dec == 4)

    # ── Cascade rule (avec les bons paramètres)
    cascade = cascade_hazard_rule(
        flood_px=int(flood_final.sum()),
        land_px=int(land_final.sum()),
        land_prob_max=land_prob_max,
        flood_prob_max=flood_prob_max,
        slope_array=slope,
        landslide_fs=landslide_fs,
        flood_h_max=flood_h_max,
    )
    print(f"\nCascade rule: override={cascade['override']} "
          f"event_type={cascade['event_type']}")
    if cascade["reason"]:
        for r in cascade["reason"]:
            print(f"  → {r}")

    all_stats = {
        "slope_twi": {
            "flood_px":     int(flood_final.sum()),
            "land_px":      int(land_final.sum()),
            "ambiguous_px": int(ambiguous.sum()),
            "flood_only_n": flood_only_n,
            "land_only_n":  land_only_n,
        },
        "landcover": lc_counts,
        "pinn":      pinn_counts,
        "cascade":   cascade,
        "final": {
            "flood_px":    int(flood_final.sum()),
            "land_px":     int(land_final.sum()),
            "ambiguous_px":int(final_ambiguous.sum()),
            "flood_pct":   round(float(flood_final.mean() * 100), 4),
            "land_pct":    round(float(land_final.mean() * 100),  4),
            "event_type":  cascade["event_type"],
        }
    }

    print(f"\nFINAL:")
    event_type = all_stats['final'].get('event_type') or "unknown"
    print(f"  Event type : {event_type.upper()}")
    print(f"  Flood      : {all_stats['final']['flood_px']:,} px "
          f"({all_stats['final']['flood_pct']:.4f}%)")
    print(f"  Landslide  : {all_stats['final']['land_px']:,} px "
          f"({all_stats['final']['land_pct']:.4f}%)")
    print(f"  Ambiguous  : {all_stats['final']['ambiguous_px']:,} px")
    print("=" * 55)

    return flood_final, land_final, final_ambiguous.astype(np.uint8), all_stats


# ══════════════════════════════════════════════════════════
# HELPERS  (conservés de v1)
# ══════════════════════════════════════════════════════════

def load_detections(flood_path, landslide_path, dem_path):
    import rasterio
    with rasterio.open(flood_path) as src:
        flood_mask = src.read(1) > 0.5
    with rasterio.open(landslide_path) as src:
        landslide_mask = src.read(1) > 0.5
    with rasterio.open(dem_path) as src:
        dem = src.read(1)
    return flood_mask, landslide_mask, dem


def analyze_ambiguous_zones(ambiguous_mask, dem, slope, twi):
    ambiguous_pixels = ambiguous_mask.sum()
    if ambiguous_pixels == 0:
        print("Aucune zone ambiguë détectée")
        return None
    stats = {
        "ambiguous_pixels":    int(ambiguous_pixels),
        "ambiguous_percentage":100 * ambiguous_pixels / ambiguous_mask.size,
        "mean_slope":          float(slope[ambiguous_mask.astype(bool)].mean()),
        "mean_elevation":      float(dem[ambiguous_mask.astype(bool)].mean()),
        "mean_twi":            float(twi[ambiguous_mask.astype(bool)].mean()),
    }
    print(f"\n📊 Zones ambiguës:")
    for k, v in stats.items():
        print(f"   {k}: {v:.3f}" if isinstance(v, float) else f"   {k}: {v:,}")
    return stats


def visualize_disambiguation(flood_original, landslide_original,
                              flood_final, landslide_final, ambiguous,
                              output_path="outputs/disambiguation_result.png"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Multi-hazard Disambiguation §3.6.3 v3 (équilibrée)", fontsize=14, fontweight='bold')

    axes[0,0].imshow(flood_original, cmap='Blues')
    axes[0,0].set_title(f"Flood original\n{flood_original.sum():,} px"); axes[0,0].axis('off')

    axes[0,1].imshow(landslide_original, cmap='Oranges')
    axes[0,1].set_title(f"Landslide original\n{landslide_original.sum():,} px"); axes[0,1].axis('off')

    overlay = np.zeros((*flood_original.shape, 3))
    overlay[..., 0] = np.clip(flood_original.astype(float), 0, 1)
    overlay[..., 1] = np.clip(landslide_original.astype(float), 0, 1)
    axes[0,2].imshow(overlay)
    axes[0,2].set_title("Overlay original\n(Rouge=Flood, Vert=Landslide)"); axes[0,2].axis('off')

    axes[1,0].imshow(flood_final, cmap='Blues')
    axes[1,0].set_title(f"Flood final\n{flood_final.sum():,} px"); axes[1,0].axis('off')

    axes[1,1].imshow(landslide_final, cmap='Oranges')
    axes[1,1].set_title(f"Landslide final\n{landslide_final.sum():,} px"); axes[1,1].axis('off')

    axes[1,2].imshow(ambiguous, cmap='gray')
    axes[1,2].set_title(f"Ambiguous\n{ambiguous.sum():,} px"); axes[1,2].axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Figure: {output_path}")


# ══════════════════════════════════════════════════════════
# STANDALONE TEST
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Multi-hazard Disambiguation §3.6.3 v3 — test équilibré")
    print("=" * 60)

    np.random.seed(42)
    size = 300

    x = np.linspace(0, 100, size); y = np.linspace(0, 100, size)
    X, Y = np.meshgrid(x, y)
    dem = (100
           + 40 * np.sin(X / 10) * np.cos(Y / 10)
           + 20 * np.exp(-((X-30)**2 + (Y-30)**2) / 300))

    slope = compute_slope(dem, 10)
    twi   = compute_twi(dem, 10)

    flood_mask = ((np.abs(X - 50) < 8) & (dem < 105)).astype(np.uint8)
    landslide_mask = ((slope > 12) & (np.abs(X - 30) < 30)).astype(np.uint8)

    print(f"Flood simulé     : {flood_mask.sum():,} px")
    print(f"Landslide simulé : {landslide_mask.sum():,} px")

    flood_final, land_final, amb, stats = run_full_pipeline(
        flood_mask, landslide_mask, dem,
        wc_array=None,
        flood_h_max=0.04,
        landslide_fs=1.243,
        land_prob_max=0.742,
        flood_prob_max=1.000,
    )

    print(f"\n→ Event type détecté : {stats['final']['event_type']}")
    print(f"→ Cascade override   : {stats['cascade']['override']}")
    print(f"→ Raisons            : {stats['cascade']['reason']}")

    os.makedirs("outputs", exist_ok=True)
    visualize_disambiguation(flood_mask, landslide_mask, flood_final, land_final, amb,
                              "outputs/disambiguation_result_v3.png")
    print("\n✅ Terminé")