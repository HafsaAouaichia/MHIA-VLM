"""
MHIA-VLM — Rapport opérationnel post-événement
Format : rapport automatique d'aide à la décision, NON OFFICIEL, à valider sur le terrain
Structure : résumé + zones classées + actions suggérées + données satellitaires + indicateurs physiques + notes et limites
"""
import io
import os
from datetime import datetime

import numpy as np
from src.config import model_card as MC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable, PageBreak, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY

C_NAVY    = colors.HexColor("#0D1B2A")
C_BLUE    = colors.HexColor("#1A3A5C")
C_ACCENT  = colors.HexColor("#2E5FA3")
C_RED     = colors.HexColor("#B91C1C")
C_ORANGE  = colors.HexColor("#B45309")
C_GREEN   = colors.HexColor("#15803D")
C_GRAY    = colors.HexColor("#4B5563")
C_LGRAY   = colors.HexColor("#9CA3AF")
C_BORDER  = colors.HexColor("#D1D5DB")
C_BG      = colors.HexColor("#F8FAFC")
C_BG2     = colors.HexColor("#EFF6FF")
C_WHITE   = colors.white
C_CRIT    = colors.HexColor("#FEF2F2")
C_CRIT_B  = colors.HexColor("#FECACA")


def fig_to_rl(fig, width_cm=16, max_h_cm=10, dpi=110):
    buf = io.BytesIO()
    w_in = fig.get_size_inches()[0]
    h_in = fig.get_size_inches()[1]
    aspect = h_in / w_in
    w = width_cm * cm
    h = min(w * aspect, max_h_cm * cm)
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    img = RLImage(buf, width=w, height=h)
    img.hAlign = 'CENTER'
    return img


def make_flood_figure(prob_map, flood_map, rgb):
    fig, axes = plt.subplots(1, 3 if rgb is not None else 2, figsize=(14, 4))
    fig.patch.set_facecolor('white')
    idx = 0
    if rgb is not None:
        axes[idx].imshow(rgb)
        axes[idx].set_title("Sentinel-2 RGB post-événement", fontsize=8, fontweight='bold')
        axes[idx].axis('off'); idx += 1
    im = axes[idx].imshow(prob_map, cmap='RdYlBu_r', vmin=0, vmax=1)
    axes[idx].set_title("Carte de probabilité flood", fontsize=8, fontweight='bold')
    axes[idx].axis('off')
    plt.colorbar(im, ax=axes[idx], fraction=0.046, shrink=0.8, label='P(inondation)'); idx += 1
    if rgb is not None:
        axes[idx].imshow(rgb)
    ov = np.zeros((*flood_map.shape, 4), dtype=np.float32)
    ov[flood_map == 1] = [0.18, 0.36, 0.78, 0.65]
    axes[idx].imshow(ov)
    axes[idx].set_title(f"Zones détectées — {flood_map.sum():,} pixels", fontsize=8, fontweight='bold')
    axes[idx].axis('off')
    axes[idx].legend(handles=[Patch(color=[0.18,0.36,0.78], label='Zones inondées')], loc='lower right', fontsize=7)
    plt.tight_layout(pad=1.0)
    return fig


def generate_pdf(
    flood_stats=None,
    flood_prob_map=None,
    flood_map=None,
    rgb=None,
    pinn_flood=None,
    pinn_landslide=None,
    vlm_result=None,
    flood_zones=None,
    land_zones=None,
    event_name="Algiers · Oct 2021",
    output_path="outputs/reports/mhia_vlm_report.pdf",
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(output_path, pagesize=A4,
        rightMargin=1.8*cm, leftMargin=1.8*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm)

    styles = getSampleStyleSheet()
    story  = []
    now    = datetime.now()
    now_str = now.strftime("%d/%m/%Y %H:%M UTC")
    sitrep_id = f"SITREP-{now.strftime('%Y%m%d-%H%M')}"

    def S(name, **kw):
        return ParagraphStyle(name, parent=styles['Normal'], **kw)

    title_s  = S('T',   fontSize=18, textColor=C_NAVY, alignment=TA_CENTER, fontName='Helvetica-Bold', spaceAfter=2)
    sub_s    = S('Sub', fontSize=9,  textColor=C_GRAY, alignment=TA_CENTER, spaceAfter=2)
    sec_s    = S('Sec', fontSize=11, textColor=C_WHITE, fontName='Helvetica-Bold', spaceAfter=0, spaceBefore=0, leftIndent=6)
    body_s   = S('B',   fontSize=9,  textColor=C_NAVY, spaceAfter=4, leading=13, alignment=TA_JUSTIFY)
    cap_s    = S('Cap', fontSize=7,  textColor=C_LGRAY, alignment=TA_CENTER, fontName='Helvetica-Oblique', spaceAfter=6)
    small_s  = S('Sm',  fontSize=8,  textColor=C_GRAY, spaceAfter=3)
    footer_s = S('F',   fontSize=7,  textColor=C_LGRAY, alignment=TA_CENTER)

    def section_header(title, color=C_BLUE):
        tbl = Table([[Paragraph(title, sec_s)]], colWidths=[17.4*cm])
        tbl.setStyle(TableStyle([
            ('BACKGROUND',    (0,0), (-1,-1), color),
            ('TOPPADDING',    (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING',   (0,0), (-1,-1), 8),
        ]))
        return tbl

    def kv_table(rows, col1=7*cm, col2=10.4*cm):
        data = [[Paragraph(f'<b>{k}</b>', small_s), Paragraph(str(v), small_s)] for k,v in rows]
        tbl = Table(data, colWidths=[col1, col2])
        tbl.setStyle(TableStyle([
            ('GRID',          (0,0), (-1,-1), 0.3, C_BORDER),
            ('BACKGROUND',    (0,0), (0,-1),  C_BG),
            ('TOPPADDING',    (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING',   (0,0), (-1,-1), 6),
            ('RIGHTPADDING',  (0,0), (-1,-1), 6),
            ('ROWBACKGROUNDS',(0,0), (-1,-1), [C_WHITE, C_BG]),
        ]))
        return tbl

    # ── EN-TÊTE ──────────────────────────────────────────────
    header_data = [[
        Paragraph("<b>MHIA-VLM — RAPPORT AUTOMATIQUE D'AIDE À LA DÉCISION</b><br/>Document non officiel · sorties de modèles, à valider sur le terrain",
                  S('hh', fontSize=8, textColor=C_WHITE, fontName='Helvetica-Bold', leading=12)),
        Paragraph(f"<b>{sitrep_id}</b><br/>{now_str}",
                  S('hhr', fontSize=8, textColor=C_BG2, alignment=TA_RIGHT, leading=12)),
    ]]
    hdr_tbl = Table(header_data, colWidths=[11*cm, 6.4*cm])
    hdr_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), C_NAVY),
        ('TOPPADDING',    (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING',   (0,0), (0,-1),  10),
        ('RIGHTPADDING',  (-1,0),(-1,-1), 10),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(hdr_tbl)
    story.append(Spacer(1, 0.4*cm))

    vlm     = vlm_result or {}
    fld     = vlm.get("flood", {})
    lnd     = vlm.get("landslide", {})
    ev_type = ("AUCUN ÉVÉNEMENT CONFIRMÉ" if vlm.get("event_type") == "no_confirmed_event"
               else vlm.get("event_type", "flash_flood").replace("_"," ").upper())
    sev     = vlm.get("severity", "moderate").upper()
    sev_color = C_RED if sev in ("CRITICAL","HIGH","HAUTE") else C_ORANGE if sev=="MODERATE" else C_GREEN

    story.append(Paragraph(f"RAPPORT D'ÉVALUATION D'IMPACT — {ev_type}", title_s))
    story.append(Paragraph(event_name, S('en', fontSize=13, textColor=C_ACCENT, alignment=TA_CENTER, fontName='Helvetica-Bold', spaceAfter=2)))
    story.append(Paragraph(f"Rapport généré automatiquement par le système MHIA-VLM · {now_str}", sub_s))
    story.append(Spacer(1, 0.3*cm))

    sev_data = [[
        Paragraph(f"TYPE D'ÉVÉNEMENT : {ev_type}", S('sv', fontSize=10, textColor=C_WHITE, fontName='Helvetica-Bold')),
        Paragraph(f"SÉVÉRITÉ : {sev}", S('sv2', fontSize=10, textColor=C_WHITE, fontName='Helvetica-Bold', alignment=TA_CENTER)),
        Paragraph(f"SCORE : {vlm.get('confidence_score',0):.2f}", S('sv3', fontSize=10, textColor=C_WHITE, fontName='Helvetica-Bold', alignment=TA_RIGHT)),
    ]]
    sev_tbl = Table(sev_data, colWidths=[6*cm, 6*cm, 5.4*cm])
    sev_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), sev_color),
        ('TOPPADDING',    (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING',   (0,0), (-1,-1), 8),
        ('RIGHTPADDING',  (0,0), (-1,-1), 8),
    ]))
    story.append(sev_tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── DONNÉES ──────────────────────────────────────────────
    fp_px  = flood_stats.get("flooded_pixels", 0)       if flood_stats else fld.get("flooded_pixels", 0)
    fp_pct = flood_stats.get("flood_percentage", 0)     if flood_stats else fld.get("flood_percentage", 0)
    fp_km2 = flood_stats.get("affected_area_km2", 0)   if flood_stats else fld.get("affected_area_km2", 0)
    fp_max = flood_stats.get("max_probability", 0)      if flood_stats else fld.get("max_probability", 0)
    lp_px  = lnd.get("landslide_pixels", 0)
    lp_pct = lnd.get("landslide_percentage", 0)
    lp_km2 = lnd.get("affected_area_km2") or round(lp_px * 0.0001, 2)
    h_max  = pinn_flood.get("max_height_m", "—")        if pinn_flood     else "—"
    fs_val = pinn_landslide.get("fs", "—")              if pinn_landslide else "—"
    if isinstance(fs_val, (int, float)):
        fs_val = round(fs_val, 2)
    pore   = pinn_landslide.get("pore_pressure_kpa","—") if pinn_landslide else "—"
    fz_top = (flood_zones or [])[0].get("display_name","—") if (flood_zones or []) else fld.get("affected_zones",["—"])[0] if fld.get("affected_zones") else "—"
    lz_top = (land_zones  or [])[0].get("display_name","—") if (land_zones  or []) else lnd.get("affected_zones",["—"])[0] if lnd.get("affected_zones") else "—"
    compound = "compound" in vlm.get("event_type","")

    # ── 1. RÉSUMÉ OPÉRATIONNEL ───────────────────────────────
    story.append(section_header("1.  RÉSUMÉ OPÉRATIONNEL"))
    story.append(Spacer(1, 0.2*cm))

    summary_text = (
        f"Le système d'analyse multi-aléas MHIA-VLM a été activé pour cette analyse (<b>{event_name}</b>). "
        f"L'analyse par imagerie satellitaire (Sentinel-1 SAR + Sentinel-2 optique + MNT Copernicus) "
        f"combinée à des modèles de deep learning et des simulations physiques (PINN) a permis d'identifier "
    )
    if fld.get("detected"):
        summary_text += f"<b>{fp_px:,} pixels inondés</b> représentant <b>{fp_km2} km²</b> de surface affectée"
        summary_text += (", " if (compound and lnd.get("detected")) else ". ")
    if compound and lnd.get("detected"):
        summary_text += f"ainsi que <b>{lp_px:,} pixels de glissement de terrain</b> ({lp_km2} km²). "
    elif not fld.get("detected") and lnd.get("detected"):
        summary_text += f"<b>{lp_px:,} pixels de glissement de terrain</b> sur <b>{lp_km2} km²</b>. "
    if not fld.get("detected") and not lnd.get("detected"):
        summary_text += "aucun pixel d'inondation ou de glissement n'est retenu après filtrage. "
    elif vlm.get("event_type") == "no_confirmed_event":
        summary_text += "Aucun aléa n'est confirmé par la règle du §5 : les pixels détectés sont des candidats à vérifier. "
    if pinn_flood:
        summary_text += f"La hauteur maximale d'eau simulée (indicative) est de <b>{h_max} m</b>. "
    else:
        summary_text += "La simulation PINN d'inondation n'a pas été calculée (aucune zone ou MNT indisponible). "
    if pinn_landslide:
        summary_text += f"Le facteur de sécurité indicatif de la pente est <b>FS={fs_val}</b> (FS &lt; 1 : rupture ; entre 1 et 1,5 : marge réduite). "
    else:
        summary_text += "La simulation PINN de glissement n'a pas été calculée (aucune zone ou MNT indisponible). "
    summary_text += f"Zone prioritaire flood : <b>{fz_top}</b>."
    if compound and lnd.get("detected"):
        summary_text += f" Zone prioritaire glissement : <b>{lz_top}</b>."
    story.append(Paragraph(summary_text, body_s))
    story.append(Spacer(1, 0.15*cm))

    sum_data = [
        ["Paramètre", "Flood / Inondation", "Glissement de terrain"],
        ["Pixels détectés",    f"{fp_px:,}",              f"{lp_px:,}"],
        ["Surface affectée",   f"{fp_km2} km²",           f"{lp_km2} km²"],
        ["Couverture (%)",     f"{fp_pct:.4f}%",          f"{lp_pct:.4f}%"],
        ["Probabilité max",    f"{fp_max:.3f}",            f"{lnd.get('max_probability',0):.3f}"],
        ["Confirmé par la règle (§5)",
         "oui" if vlm.get("event_type") in ("flash_flood", "compound_hazard") and fld.get("detected") else "non",
         "oui" if vlm.get("event_type") in ("landslide", "compound_hazard") else "non (candidats à vérifier)" if lp_px else "non"],
        ["Zone prioritaire",   Paragraph(str(fz_top), S('zc1', fontSize=8, alignment=TA_CENTER)),
                               Paragraph(str(lz_top), S('zc2', fontSize=8, alignment=TA_CENTER))],
        ["Simulation PINN",    f"h_max = {h_max} m" if pinn_flood else "non calculé",      f"FS = {fs_val} · P = {pore} kPa" if pinn_landslide else "non calculé"],
    ]
    sum_tbl = Table(sum_data, colWidths=[5.5*cm, 6*cm, 5.9*cm])
    sum_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  C_BLUE),
        ('TEXTCOLOR',     (0,0), (-1,0),  C_WHITE),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 8),
        ('GRID',          (0,0), (-1,-1), 0.3, C_BORDER),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [C_WHITE, C_BG]),
        ('TOPPADDING',    (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('ALIGN',         (1,0), (-1,-1), 'CENTER'),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(sum_tbl)
    story.append(Spacer(1, 0.35*cm))

    # ── 2. ZONES PRIORITAIRES ────────────────────────────────
    story.append(section_header("2.  ZONES PRIORITAIRES ET ACTIONS RECOMMANDÉES", color=C_RED))
    story.append(Spacer(1, 0.2*cm))

    all_zones_display = []
    for i, z in enumerate((flood_zones or [])[:5]):
        all_zones_display.append({"rank":i+1,"type":"FLOOD","name":z.get("display_name","—"),"address":z.get("address","—")[:70],"lat":z.get("centroid_lat",0),"lon":z.get("centroid_lon",0),"pixels":z.get("pixels",0),"priority":z.get("priority","—"),"score":z.get("priority_score",0)})
    for i, z in enumerate((land_zones or [])[:5]):
        all_zones_display.append({"rank":i+1,"type":"LANDSLIDE","name":z.get("display_name","—"),"address":z.get("address","—")[:70],"lat":z.get("centroid_lat",0),"lon":z.get("centroid_lon",0),"pixels":z.get("pixels",0),"priority":z.get("priority","—"),"score":z.get("priority_score",0)})

    if all_zones_display:
        zone_data = [["#","Type","Localité / Adresse","Coordonnées","Pixels","Priorité"]]
        type_colors_bg = []
        for i, z in enumerate(all_zones_display):
            bg = colors.HexColor("#DBEAFE") if z["type"]=="FLOOD" else colors.HexColor("#FEF3C7")
            type_colors_bg.append(('BACKGROUND', (1,i+1), (1,i+1), bg))
            zone_data.append([
                str(z["rank"]),
                Paragraph(f'<b>{z["type"]}</b>', S('zt', fontSize=7, textColor=C_NAVY, fontName='Helvetica-Bold')),
                Paragraph(f'<b>{z["name"]}</b><br/><font size="6" color="#6B7280">{z["address"]}</font>', S('za', fontSize=7, textColor=C_NAVY, leading=9)),
                f'{z["lat"]:.4f}°N\n{z["lon"]:.4f}°E',
                f'{z["pixels"]:,}',
                Paragraph(f'<b>{z["priority"]}</b>', S('zp', fontSize=7, fontName='Helvetica-Bold',
                    textColor=C_RED if z["priority"]=="CRITIQUE" else C_ORANGE if z["priority"]=="ÉLEVÉ" else C_ACCENT)),
            ])
        zone_tbl = Table(zone_data, colWidths=[0.6*cm, 2*cm, 7*cm, 2.4*cm, 1.8*cm, 2*cm])
        zone_style = [
            ('BACKGROUND',    (0,0), (-1,0),  C_NAVY),
            ('TEXTCOLOR',     (0,0), (-1,0),  C_WHITE),
            ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0), (-1,-1), 7),
            ('GRID',          (0,0), (-1,-1), 0.3, C_BORDER),
            ('ROWBACKGROUNDS',(0,1), (-1,-1), [C_WHITE, C_BG]),
            ('TOPPADDING',    (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING',   (0,0), (-1,-1), 5),
            ('ALIGN',         (0,0), (0,-1),  'CENTER'),
            ('ALIGN',         (3,0), (5,-1),  'CENTER'),
            ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
        ] + type_colors_bg
        zone_tbl.setStyle(TableStyle(zone_style))
        story.append(zone_tbl)
        story.append(Spacer(1, 0.25*cm))

    f_actions = fld.get("recommended_actions", ["Déployer équipe d'évaluation terrain","Surveiller les oueds et cours d'eau","Informer la population des zones à risque"])
    l_actions = lnd.get("recommended_actions", []) if lnd.get("detected") else []
    all_actions = [(a,"FLOOD","IMMÉDIATE" if i==0 else "PRIORITAIRE") for i,a in enumerate(f_actions[:3])]
    all_actions += [(a,"LANDSLIDE","IMMÉDIATE" if i==0 else "PRIORITAIRE") for i,a in enumerate(l_actions[:2])]
    if vlm.get("event_type") == "no_confirmed_event":
        all_actions = [(a, "—", "VÉRIFICATION") for a in f_actions[:1]]

    actions_data = [["#","Action recommandée","Type","Urgence"]]
    for i,(act,typ,urg) in enumerate(all_actions):
        actions_data.append([str(i+1), act, typ,
            Paragraph(f'<b>{urg}</b>', S('ac', fontSize=7, fontName='Helvetica-Bold',
                textColor=C_RED if urg=="IMMÉDIATE" else C_ORANGE))])
    act_tbl = Table(actions_data, colWidths=[0.7*cm, 11*cm, 2.5*cm, 3.2*cm])
    act_tbl.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,0),  C_RED),
        ('TEXTCOLOR',     (0,0), (-1,0),  C_WHITE),
        ('FONTNAME',      (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 8),
        ('GRID',          (0,0), (-1,-1), 0.3, C_BORDER),
        ('ROWBACKGROUNDS',(0,1), (-1,-1), [C_WHITE, C_BG]),
        ('TOPPADDING',    (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING',   (0,0), (-1,-1), 6),
        ('ALIGN',         (0,0), (0,-1),  'CENTER'),
        ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(act_tbl)
    story.append(Spacer(1, 0.35*cm))

    # ── 3. DONNÉES SATELLITAIRES ─────────────────────────────
    story.append(section_header("3.  ANALYSE DES DONNÉES SATELLITAIRES (EO)"))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "L'analyse bi-temporelle repose sur Sentinel-1 SAR (toutes conditions météo) et Sentinel-2 optique. "
        f"Le modèle SegFormer-B2 22 canaux a détecté <b>{fp_px:,} pixels flood</b> "
        f"avec probabilité maximale <b>{fp_max:.3f}</b>.", body_s))

    if flood_prob_map is not None and flood_map is not None:
        try:
            fig_f = make_flood_figure(flood_prob_map, flood_map, rgb)
            story.append(fig_to_rl(fig_f, width_cm=16, max_h_cm=8))
            plt.close(fig_f)
            story.append(Paragraph("Figure 1 — Sentinel-2 RGB · Carte de probabilité · Zones détectées", cap_s))
        except Exception:
            pass

    story.append(kv_table([
        ("Source satellitaire",           "Sentinel-1 SAR (VV/VH) + Sentinel-2 (B02-B12) + DEM Copernicus"),
        ("Résolution spatiale",           "10 m · Stack 22 canaux"),
        ("Modèle flood",                  f"{MC.FLOOD_MODEL} · IoU test {MC.FLOOD_IOU_FULL:.3f} (entrée complète), {MC.FLOOD_IOU_SAR_ONLY:.3f} (SAR seul) · ECE {MC.FLOOD_ECE:.4f}"),
        ("Modèle landslide",              f"{MC.LANDSLIDE_MODEL} · IoU test {MC.LANDSLIDE_IOU_OFFICIAL:.3f} (partition officielle L4S) · ECE {MC.LANDSLIDE_ECE:.4f}"),
        ("Occupation du sol",             "ESA WorldCover 10 m (statistiques d'exposition ; non disponible pour certaines scènes)"),
        ("Pixels inondés",                f"{fp_px:,} px · {fp_pct:.4f}% · {fp_km2} km²"),
        ("Pixels glissement",             f"{lp_px:,} px · {lp_pct:.4f}% · {lp_km2} km²"),
    ]))
    story.append(Spacer(1, 0.35*cm))

    # ── 4. PINN ──────────────────────────────────────────────
    story.append(section_header("4.  SIMULATIONS PHYSIQUES — PINN"))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "<b>Onde cinématique (PINN)</b> donne une hauteur d'eau de ruissellement pour un scénario de pluie fixé, calculée sur les pixels détectés "
        "à partir de la pente et de la longueur amont du MNT. "
        "<b>Consolidation (PINN) + pente infinie</b> donne un facteur de sécurité pour des paramètres de sol supposés. "
        "Les deux PINN sont vérifiés contre des solutions analytiques (erreur L2 relative de 0,8 % et 0,3 %) ; leurs sorties sont des indicateurs "
        "de scénario, non calibrés sur des mesures, et ne remplacent pas une étude hydraulique ou géotechnique.", body_s))
    story.append(kv_table([
        ("Onde cinématique · h_max", f"{h_max} m (scénario : pluie {pinn_flood.get('rain_mmh')} mm/h, 1 h)" if pinn_flood else "non calculé"),
        ("Consolidation · FS", f"FS = {fs_val} médian (FS < 1 : instable ; 1 à 1,5 : marge réduite) · paramètres supposés : {pinn_landslide.get('assumptions', '')}" if pinn_landslide else "non calculé"),
        ("Pression pores",    f"P = {pore} kPa" if pinn_landslide else "non calculé"),
        ("Score de confiance", f"{vlm.get('confidence_score',0):.3f} (heuristique : probabilité max. et couverture)"),
    ]))
    story.append(Spacer(1, 0.35*cm))

    # ── 5. RÈGLES DE CLASSIFICATION ────────────────────────────────
    story.append(section_header("5.  CLASSIFICATION DU TYPE D'ÉVÉNEMENT"))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "Le type d'événement est déterminé par des règles fixées à la main, à partir des statistiques des deux détecteurs "
        "; les indicateurs PINN corroborent sans décider ; il n'a pas été évalué sur des événements de référence.", body_s))
    story.append(kv_table([
        ("Inondation confirmée",   "probabilité max. > 0,6 et plus de 1 000 pixels (glissement : probabilité max. > 0,6 et plus de 200 pixels)"),
        ("Glissement confirmé",    "probabilité max. > 0,6 et plus de 200 pixels (FS < 1,5 : corroboration, sans effet sur la décision)"),
        ("Événement composé",      "inondation et glissement confirmés"),
        ("Résultat de cette analyse", ev_type),
    ]))
    story.append(Spacer(1, 0.35*cm))

    # ── 6. VLM SITREP ────────────────────────────────────────
    story.append(section_header("6.  SITREP AUTO-GÉNÉRÉ"))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        ("Les champs structurés (type, sévérité, zones, actions) sont calculés par des règles à partir des détections. "
         f"Mode de rédaction : <b>{vlm.get('vlm_mode','—')}</b> ({vlm.get('inference_time_s',0)} s)."), body_s))
    if vlm.get("narrative"):
        story.append(Paragraph(f"<i>Synthèse rédigée :</i> {vlm['narrative']}", body_s))
    story.append(kv_table([
        ("Identifiant",            sitrep_id),
        ("Type d'événement",       ev_type),
        ("Sévérité",               sev),
        ("Score de confiance",     f"{vlm.get('confidence_score',0):.3f} (heuristique)"),
        ("Zone flood prioritaire", fz_top),
        ("Zone landslide",         lz_top),
        ("Mode de rédaction",       vlm.get("vlm_mode","—")),
        ("Temps d'inférence",      f"{vlm.get('inference_time_s',0)} s"),
    ]))
    story.append(Spacer(1, 0.35*cm))

    # ── 7. NOTES ─────────────────────────────────────────────
    story.append(section_header("7.  NOTES TECHNIQUES ET LIMITES", color=C_GRAY))
    story.append(Spacer(1, 0.2*cm))
    for label, text in [
        ("Données optiques", "Le SAR Sentinel-1 fonctionne par tous temps ; l'optique Sentinel-2 peut être masqué par les nuages (mode SAR seul, précision plus faible)."),
        ("Résolution",       "10 m. Composantes isolées filtrées (moins de 100 pixels pour l'inondation, 50 pour le glissement)."),
        ("Classement des zones", "La priorité est relative : elle compare les zones de cette scène entre elles (taille et probabilité moyenne) et n'est pas un niveau de risque absolu."),
        ("Indicateurs PINN", "Hauteur d'eau (scénario de pluie) et facteur de sécurité (paramètres de sol supposés), calculés à partir du MNT ; non calibrés sur des mesures."),
        ("Géocodage",        "OpenStreetMap / Nominatim (instance publique, une requête par seconde) ; en cas d'échec, la zone est désignée par ses coordonnées."),
        ("Validation",       "Aucune vérité terrain n'existe pour cet événement : résultats à confirmer par inspection avant toute décision opérationnelle."),
    ]:
        story.append(Paragraph(f"<b>{label} :</b> {text}", small_s))

    # ── PIED DE PAGE ─────────────────────────────────────────
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER))
    story.append(Spacer(1, 0.15*cm))
    ft = Table([[
        Paragraph(f"MHIA-VLM · {sitrep_id}", footer_s),
        Paragraph(f"Généré le {now_str} · Document automatique non officiel",
                  S('fr', fontSize=7, textColor=C_LGRAY, alignment=TA_RIGHT)),
    ]], colWidths=[9*cm, 8.4*cm])
    ft.setStyle(TableStyle([('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
    story.append(ft)

    doc.build(story)
    return output_path