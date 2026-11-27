"""
pinn_flood_run() et pinn_land_run() : modules physiques calcules SUR LA SCENE a partir du MNT.

Inondation : PINN onde cinematique (ruissellement sur versant). Pour chaque pixel detecte, la longueur amont vient de
l'accumulation d'ecoulement D8 du MNT, la pente de la pente de plus forte descente D8 ; la pluie et la duree sont des
parametres de SCENARIO (pas des estimations).
Glissement : PINN de consolidation (pression interstitielle) + facteur de securite en pente infinie, pente issue du MNT.
Parametres du sol supposes (c, phi, rho, H) : indice de susceptibilite, pas une prediction calibree.
"""
import math
import numpy as np
import torch
from scipy.ndimage import zoom

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCENARIO = dict(rain_mmh=50.0, duration_h=1.0, manning_n=0.05,
                land_hs_m=1.0, land_event_hours=72.0, land_cv=5e-5, land_H=8.0,
                c_pa=8000.0, phi_deg=25.0, rho=2000.0, window_px=250)

# conserve pour compatibilite avec pipeline_section
def extract_dem_value(dem_array, x_m, y_m, transform):
    if dem_array is None or transform is None:
        return 0.0
    col = int((x_m - transform[2]) / transform[0]); row = int((transform[5] - y_m) / abs(transform[4]))
    if 0 <= row < dem_array.shape[0] and 0 <= col < dem_array.shape[1]:
        v = float(dem_array[row, col])
        return 0.0 if abs(v) < 0.5 else v
    return 0.0


def _get_valid_dem_near(dem_array, x_m, y_m, transform, max_radius_px=500):
    from scipy.ndimage import distance_transform_edt
    if dem_array is None or transform is None:
        return None, x_m, y_m, None
    col0 = int((x_m - transform[2]) / transform[0]); row0 = int((transform[5] - y_m) / abs(transform[4]))
    H, W = dem_array.shape
    if not (0 <= row0 < H and 0 <= col0 < W):
        return None, x_m, y_m, None
    valid = (dem_array > 0.5) & ~np.isnan(dem_array)
    if valid.sum() == 0:
        return None, x_m, y_m, None
    _, idx = distance_transform_edt(~valid, return_indices=True)
    r, c = int(idx[0][row0, col0]), int(idx[1][row0, col0])
    px = abs(transform[0]); d = math.hypot(row0 - r, col0 - c) * px
    if d <= max_radius_px * px:
        return float(dem_array[r, c]), transform[2] + c * transform[0], transform[5] - r * px, d
    return None, x_m, y_m, None


def _flow_d8(dem):
    """Accumulation d'ecoulement D8 (en cellules) et pente de descente maximale (m/m) ; dem en metres, pas = 1 cellule."""
    n, m = dem.shape
    acc = np.ones((n, m), np.float64)
    smax = np.zeros((n, m), np.float64)
    order = np.argsort(-dem, axis=None)
    nb = ((-1, -1, math.sqrt(2)), (-1, 0, 1.0), (-1, 1, math.sqrt(2)), (0, -1, 1.0), (0, 1, 1.0),
          (1, -1, math.sqrt(2)), (1, 0, 1.0), (1, 1, math.sqrt(2)))
    d = dem.tolist(); a = acc.tolist(); s = smax.tolist()
    for idx in order.tolist():
        i, j = divmod(idx, m)
        best, bi, bj = 0.0, -1, -1
        zi = d[i][j]
        for di, dj, w in nb:
            ii, jj = i + di, j + dj
            if 0 <= ii < n and 0 <= jj < m:
                g = (zi - d[ii][jj]) / w
                if g > best:
                    best, bi, bj = g, ii, jj
        s[i][j] = best
        if bi >= 0:
            a[bi][bj] += a[i][j]
    return np.array(a), np.array(s)


def _window(prob_map, thr, dem_array, transform, win, whole_scene=False):
    """Fenetre de 2*win pixels centree sur la zone la plus dense en pixels detectes sur terre
    (toute la scene si whole_scene). Renvoie (dem_w, mask_w, px_m, (r0,c0)) ou None."""
    if prob_map is None or dem_array is None or transform is None:
        return None
    dem = np.asarray(dem_array, np.float32)
    px = abs(transform[0])
    if dem.shape != prob_map.shape:
        px = px * dem.shape[1] / prob_map.shape[1]
        dem = zoom(dem, (prob_map.shape[0] / dem.shape[0], prob_map.shape[1] / dem.shape[1]), order=1)
    det = (prob_map > thr) & (dem > 0.5) & np.isfinite(dem)
    if det.sum() == 0:
        return None
    if whole_scene:
        r0 = c0 = 0
        sl = (slice(None), slice(None))
    else:
        B = 50
        hh, ww = det.shape[0] // B * B, det.shape[1] // B * B
        blk = det[:hh, :ww].reshape(hh // B, B, ww // B, B).sum(axis=(1, 3)).astype(np.float64)
        k = max(2 * win // B, 1)
        cs = np.pad(blk, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        nr, nc = max(blk.shape[0] - k + 1, 1), max(blk.shape[1] - k + 1, 1)
        tot = np.empty((nr, nc))
        for a in range(nr):
            for c in range(nc):
                a2, c2 = min(a + k, blk.shape[0]), min(c + k, blk.shape[1])
                tot[a, c] = cs[a2, c2] - cs[a, c2] - cs[a2, c] + cs[a, c]
        a, c = np.unravel_index(int(np.argmax(tot)), tot.shape)
        r0 = int(np.clip(a * B, 0, max(det.shape[0] - 2 * win, 0)))
        c0 = int(np.clip(c * B, 0, max(det.shape[1] - 2 * win, 0)))
        sl = (slice(r0, r0 + 2 * win), slice(c0, c0 + 2 * win))
    mask_w = det[sl]
    if mask_w.sum() == 0:
        return None
    dem_w = np.where(np.isfinite(dem[sl]) & (dem[sl] > 0.5), dem[sl], -1.0).astype(np.float64)
    return dem_w, mask_w, float(px), (r0, c0)


def pinn_flood_run(m, flood_zones=None, transform=None, crs_epsg=None, dem_array=None, scenario=None):
    from src.pinns.physics_models import kw_depth
    sc = {**SCENARIO, **(scenario or {})}
    try:
        import streamlit as st
        w = _window(st.session_state.get("prob_map"), 0.5, dem_array, transform, sc["window_px"]) if flood_zones else None
        if w is None:
            return {"success": False, "dem_available": False, "error": "aucune zone detectee sur terre ou MNT indisponible"}
        dem_w, mask_w, px, (r0, c0) = w
        acc, smax = _flow_d8(dem_w)
        S0 = np.clip(smax / px, 1e-3, 0.3)[mask_w]
        L = (acc * px)[mask_w]
        h = kw_depth(m, L, sc["duration_h"] * 3600.0, S0, sc["manning_n"], sc["rain_mmh"], device=DEVICE)
        v = (np.sqrt(S0) / sc["manning_n"]) * np.maximum(h, 0) ** (2.0 / 3.0)
        rr, cc = np.where(mask_w)
        return {
            "max_height_m": round(float(h.max()), 3), "mean_height_m": round(float(h.mean()), 3),
            "p95_height_m": round(float(np.percentile(h, 95)), 3),
            "max_velocity_ms": round(float(v.max()), 3), "mean_velocity_ms": round(float(v.mean()), 3),
            "t_peak_s": int(sc["duration_h"] * 3600), "t_peak_min": sc["duration_h"] * 60.0,
            "rain_mmh": sc["rain_mmh"], "manning_n": sc["manning_n"], "n_pixels": int(mask_w.sum()),
            "slope_median": round(float(np.median(S0)), 4), "upslope_length_median_m": round(float(np.median(L)), 1),
            "x_center_m": round(float(transform[2] + (c0 + cc.mean()) * abs(transform[0])), 0),
            "y_center_m": round(float(transform[5] - (r0 + rr.mean()) * abs(transform[4])), 0),
            "dem_value": round(float(np.median(dem_w[mask_w])), 1), "dem_available": True, "success": True,
            "model": "kinematic-wave PINN (scenario rain)",
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"success": False, "dem_available": False, "error": str(e)}


def pinn_land_run(m, land_zones=None, transform=None, crs_epsg=None, dem_array=None, scenario=None):
    from src.pinns.physics_models import consolidation_u_base, infinite_slope_fs
    sc = {**SCENARIO, **(scenario or {})}
    try:
        import streamlit as st
        w = _window(st.session_state.get("landslide_prob"), 0.35, dem_array, transform, sc["window_px"], whole_scene=True) if land_zones else None
        if w is None:
            return {"success": False, "dem_available": False, "error": "aucune zone detectee sur terre ou MNT indisponible"}
        dem_w, mask_w, px, (r0, c0) = w
        dem_s = np.where(dem_w > 0.5, dem_w, np.nan)
        gy, gx = np.gradient(dem_s, px)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        sl = slope[mask_w]; sl = sl[np.isfinite(sl)]
        if sl.size == 0:
            return {"success": False, "dem_available": False, "error": "pente indisponible"}
        Tev = sc["land_cv"] * sc["land_event_hours"] * 3600.0 / sc["land_H"] ** 2
        ub = consolidation_u_base(m, Tev, device=DEVICE)
        u_pa = 9810.0 * sc["land_hs_m"] * ub
        fs = infinite_slope_fs(sl, u_pa, sc["c_pa"], sc["phi_deg"], sc["rho"], sc["land_H"])
        fs_med = float(np.median(fs)); fs_p5 = float(np.percentile(fs, 5)); lt1 = float((fs < 1).mean() * 100)
        stability = "INSTABLE" if fs_med < 1.0 else ("MARGE REDUITE" if fs_med < 1.5 else "STABLE")
        rr, cc = np.where(mask_w)
        return {
            "fs": round(fs_med, 2), "fs_p5": round(fs_p5, 2), "fs_lt1_pct": round(lt1, 1),
            "slope_median_deg": round(float(np.median(sl)), 1),
            "pore_pressure_kpa": round(u_pa / 1000.0, 2), "pore_pressure_pa": round(u_pa, 0),
            "t_simulation_s": int(sc["land_event_hours"] * 3600), "t_simulation_min": sc["land_event_hours"] * 60.0,
            "x_center_m": round(float(transform[2] + (c0 + cc.mean()) * abs(transform[0])), 0),
            "y_center_m": round(float(transform[5] - (r0 + rr.mean()) * abs(transform[4])), 0),
            "n_pixels": int(mask_w.sum()),
            "dem_value": round(float(np.nanmedian(dem_s[mask_w])), 1), "dem_available": True,
            "stability": stability, "risk_level": 3 if fs_med < 1.0 else (2 if fs_med < 1.5 else 1),
            "assumptions": f"c={sc['c_pa']/1000:.0f} kPa, phi={sc['phi_deg']:.0f} deg, rho={sc['rho']:.0f}, H={sc['land_H']:.0f} m, hs={sc['land_hs_m']} m",
            "success": True, "model": "consolidation PINN + infinite slope",
        }
    except Exception as e:
        import traceback; traceback.print_exc()
        return {"success": False, "dem_available": False, "error": str(e)}
