"""
Carte interactive Folium — MHIA-VLM
Affiche les zones flood (bleu) et landslide (orange) détectées.
"""
import folium
import numpy as np
import rasterio
from folium.plugins import MiniMap, Fullscreen, MousePosition
from pyproj import Transformer

ALGIERS_CENTER = [36.76, 3.06]
transformer_utm_wgs = Transformer.from_crs("EPSG:32631", "EPSG:4326", always_xy=True)


def _pixel_to_latlon(row, col, transform):
    x, y = rasterio.transform.xy(transform, row, col)
    lon, lat = transformer_utm_wgs.transform(x, y)
    return float(lat), float(lon)


def _priority_color_flood(priority):
    return {
        "CRITIQUE": "#1d4ed8",   # bleu foncé
        "ÉLEVÉ":    "#3b82f6",   # bleu moyen
        "MODÉRÉ":   "#60a5fa",   # bleu clair
        "FAIBLE":   "#93c5fd",   # bleu très clair
    }.get(priority, "#3b82f6")


def _priority_color_land(priority):
    return {
        "CRITIQUE": "#ea580c",   # orange foncé
        "ÉLEVÉ":    "#f97316",   # orange
        "MODÉRÉ":   "#fb923c",   # orange clair
        "FAIBLE":   "#fdba74",   # orange très clair
    }.get(priority, "#f97316")


def _circle_radius(pixels):
    """Rayon en mètres proportionnel à la surface détectée."""
    return max(300, min(3000, int((pixels ** 0.5) * 10)))


def build_map(
    event="flood",
    flood_prob_map=None,
    landslide_prob_map=None,
    flood_stats=None,
    landslide_stats=None,
    map_style="OpenStreetMap",
    show_hotspots=True,       # ignoré — supprimé
    show_prob_layer=False,
    show_zones=True,
    flood_zones=None,
    land_zones=None,
):
    flood_zones = flood_zones or []
    land_zones  = land_zones  or []

    # ── Centre automatique sur les zones détectées ─────────
    all_lats = (
        [z["centroid_lat"] for z in flood_zones if z.get("centroid_lat")]
        + [z["centroid_lat"] for z in land_zones  if z.get("centroid_lat")]
    )
    all_lons = (
        [z["centroid_lon"] for z in flood_zones if z.get("centroid_lon")]
        + [z["centroid_lon"] for z in land_zones  if z.get("centroid_lon")]
    )
    center = (
        [float(np.mean(all_lats)), float(np.mean(all_lons))]
        if all_lats else ALGIERS_CENTER
    )

    # ── Fond de carte ──────────────────────────────────────
    tiles_map = {
        "OpenStreetMap": ("OpenStreetMap", "© OpenStreetMap"),
        "Satellite":     (
            "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
            "© Google Satellite",
        ),
        "Hybride":       (
            "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
            "© Google Hybrid",
        ),
        "Terrain":       (
            "https://mt1.google.com/vt/lyrs=p&x={x}&y={y}&z={z}",
            "© Google Terrain",
        ),
    }
    tile_url, tile_attr = tiles_map.get(map_style, tiles_map["OpenStreetMap"])
    m = folium.Map(
        location=center,
        zoom_start=12,
        tiles=tile_url,
        attr=tile_attr,
    )

    # ── Plugins ────────────────────────────────────────────
    MiniMap(toggle_display=True, position="bottomright").add_to(m)
    Fullscreen(position="topleft").add_to(m)
    MousePosition(
        position="bottomleft",
        separator=" | Lon: ",
        prefix="Lat: ",
        num_digits=4,
    ).add_to(m)

    # ── Couche prob flood (optionnelle) ────────────────────
    if show_prob_layer and flood_prob_map is not None:
        flood_transform = None
        try:
            with rasterio.open("data/MHIA_Algiers/algiers_s2_post.tif") as src:
                flood_transform = src.transform
        except Exception:
            pass

        if flood_transform is not None:
            prob_group = folium.FeatureGroup(name="🌊 Heatmap flood", show=False)
            H, W = flood_prob_map.shape
            step = max(16, H // 200)
            for r in range(0, H, step):
                for c in range(0, W, step):
                    p = float(flood_prob_map[r, c])
                    if p < 0.3:
                        continue
                    lat, lon = _pixel_to_latlon(r, c, flood_transform)
                    col_hex  = "#1d4ed8" if p > 0.8 else "#3b82f6" if p > 0.5 else "#93c5fd"
                    folium.Circle(
                        location=[lat, lon],
                        radius=80,
                        color=col_hex, weight=0,
                        fill=True, fill_color=col_hex,
                        fill_opacity=min(0.7, p),
                    ).add_to(prob_group)
            prob_group.add_to(m)

    # ── ZONES FLOOD ────────────────────────────────────────
    if show_zones and flood_zones:
        fg_flood = folium.FeatureGroup(name="🌊 Zones inondées", show=True)
        for i, z in enumerate(flood_zones, 1):
            lat  = z.get("centroid_lat")
            lon  = z.get("centroid_lon")
            if lat is None or lon is None:
                continue
            px   = z.get("pixels", 0)
            name = z.get("display_name") or z.get("quartier") or f"Zone flood {i}"
            prio = z.get("priority", "MODÉRÉ")
            col  = _priority_color_flood(prio)
            area = z.get("area_km2", round(px * 0.0001, 2))
            prob = z.get("max_prob", 0)

            popup_html = (
                f'<div style="font-family:sans-serif;min-width:200px;">'
                f'<div style="background:{col};color:#fff;padding:6px 10px;'
                f'border-radius:4px 4px 0 0;font-weight:600;">🌊 {name}</div>'
                f'<div style="padding:8px 10px;background:#f8fafc;">'
                f'<b>Priorité :</b> <span style="color:{col};font-weight:600;">{prio}</span><br>'
                f'<b>Surface :</b> {area:.2f} km²<br>'
                f'<b>Pixels :</b> {px:,}<br>'
                f'<b>P(flood) max :</b> {prob:.3f}<br>'
                f'<b>Lat/Lon :</b> {lat:.4f}°N, {lon:.4f}°E'
                f'</div></div>'
            )

            folium.Circle(
                location=[lat, lon],
                radius=_circle_radius(px),
                color=col,
                weight=2,
                fill=True,
                fill_color=col,
                fill_opacity=0.35,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"🌊 {name} · {prio} · {area:.2f} km²",
            ).add_to(fg_flood)

            # Numéro de zone centré
            folium.Marker(
                location=[lat, lon],
                icon=folium.DivIcon(
                    html=(
                        f'<div style="font-size:12px;font-weight:700;color:#fff;'
                        f'background:{col};border-radius:50%;width:22px;height:22px;'
                        f'display:flex;align-items:center;justify-content:center;'
                        f'border:2px solid rgba(255,255,255,0.8);'
                        f'box-shadow:0 1px 4px rgba(0,0,0,0.4);">{i}</div>'
                    ),
                    icon_size=(22, 22),
                    icon_anchor=(11, 11),
                ),
                tooltip=f"Flood #{i} · {name}",
            ).add_to(fg_flood)

        fg_flood.add_to(m)

    # ── ZONES LANDSLIDE ────────────────────────────────────
    if show_zones and land_zones:
        fg_land = folium.FeatureGroup(name="⛰️ Zones glissement", show=True)
        for i, z in enumerate(land_zones, 1):
            lat  = z.get("centroid_lat")
            lon  = z.get("centroid_lon")
            if lat is None or lon is None:
                continue
            px   = z.get("pixels", 0)
            name = z.get("display_name") or z.get("quartier") or f"Zone landslide {i}"
            prio = z.get("priority", "MODÉRÉ")
            col  = _priority_color_land(prio)
            area = z.get("area_km2", round(px * 0.0001, 2))
            prob = z.get("max_prob", 0)

            popup_html = (
                f'<div style="font-family:sans-serif;min-width:200px;">'
                f'<div style="background:{col};color:#fff;padding:6px 10px;'
                f'border-radius:4px 4px 0 0;font-weight:600;">⛰️ {name}</div>'
                f'<div style="padding:8px 10px;background:#fff7ed;">'
                f'<b>Priorité :</b> <span style="color:{col};font-weight:600;">{prio}</span><br>'
                f'<b>Surface :</b> {area:.2f} km²<br>'
                f'<b>Pixels :</b> {px:,}<br>'
                f'<b>P(LS) max :</b> {prob:.3f}<br>'
                f'<b>Lat/Lon :</b> {lat:.4f}°N, {lon:.4f}°E'
                f'</div></div>'
            )

            folium.Circle(
                location=[lat, lon],
                radius=_circle_radius(px),
                color=col,
                weight=2,
                fill=True,
                fill_color=col,
                fill_opacity=0.35,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"⛰️ {name} · {prio} · {area:.2f} km²",
            ).add_to(fg_land)

            folium.Marker(
                location=[lat, lon],
                icon=folium.DivIcon(
                    html=(
                        f'<div style="font-size:12px;font-weight:700;color:#fff;'
                        f'background:{col};border-radius:50%;width:22px;height:22px;'
                        f'display:flex;align-items:center;justify-content:center;'
                        f'border:2px solid rgba(255,255,255,0.8);'
                        f'box-shadow:0 1px 4px rgba(0,0,0,0.4);">{i}</div>'
                    ),
                    icon_size=(22, 22),
                    icon_anchor=(11, 11),
                ),
                tooltip=f"LS #{i} · {name}",
            ).add_to(fg_land)

        fg_land.add_to(m)

    # ── Fallback si aucune zone ────────────────────────────
    if not flood_zones and not land_zones:
        folium.Marker(
            location=ALGIERS_CENTER,
            popup="Aucune zone détectée — lancez le pipeline.",
            icon=folium.Icon(color="gray", icon="info-sign"),
        ).add_to(m)

    # ── LÉGENDE ────────────────────────────────────────────
    n_flood = len(flood_zones)
    n_land  = len(land_zones)
    flood_px = sum(z.get("pixels", 0) for z in flood_zones)
    land_px  = sum(z.get("pixels", 0) for z in land_zones)

    legend_html = f"""
    <div style="
        position: fixed; bottom: 40px; right: 10px; z-index: 1000;
        background: #1e293b; color: #f1f5f9;
        border: 1px solid #334155; border-radius: 10px;
        padding: 14px 16px; font-family: 'Segoe UI', sans-serif;
        font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.4);
        min-width: 200px; max-width: 240px;">
      <div style="font-weight: 700; font-size: 13px; margin-bottom: 10px;
                  color: #e2e8f0; border-bottom: 1px solid #334155;
                  padding-bottom: 6px;">
        🛰️ MHIA-VLM · Légende
      </div>

      <!-- Flood -->
      <div style="margin-bottom: 8px;">
        <div style="font-weight: 600; color: #93c5fd; margin-bottom: 4px;">
          🌊 Inondation (Flood)
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#1d4ed8;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">CRITIQUE</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#3b82f6;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">ÉLEVÉ</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#60a5fa;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">MODÉRÉ</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <div style="width:12px;height:12px;background:#93c5fd;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">FAIBLE</span>
        </div>
      </div>

      <!-- Landslide -->
      <div style="margin-bottom: 10px;">
        <div style="font-weight: 600; color: #fdba74; margin-bottom: 4px;">
          ⛰️ Glissement (Landslide)
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#ea580c;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">CRITIQUE</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#f97316;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">ÉLEVÉ</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:3px;">
          <div style="width:12px;height:12px;background:#fb923c;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">MODÉRÉ</span>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <div style="width:12px;height:12px;background:#fdba74;border-radius:50%;flex-shrink:0;"></div>
          <span style="color:#cbd5e1;">FAIBLE</span>
        </div>
      </div>

      <!-- Stats -->
      <div style="border-top:1px solid #334155; padding-top:8px;
                  font-size:11px; color:#94a3b8; line-height:1.6;">
        🌊 {n_flood} zones · {flood_px:,} px<br>
        ⛰️ {n_land} zones · {land_px:,} px<br>
        <span style="color:#64748b;">
          SegFormer-B2 · IoU flood=0.787<br>
          IoU LS=0.4875 · ECE=0.016
        </span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # ── Layer control ──────────────────────────────────────
    folium.LayerControl(position="topright", collapsed=False).add_to(m)

    return m