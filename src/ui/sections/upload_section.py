"""
Section upload + preprocess — MHIA-VLM
Logique :
  - S1 pre + S1 post  : OBLIGATOIRES (2 bandes VV+VH chacun)
  - S2 post           : OPTIONNEL → si absent : mode SAR-only
  - S2 pre            : OPTIONNEL → si absent : S2_pre = S2_post (pas de delta optique)
  - DEM               : OPTIONNEL → si absent : fallback DEM Algiers

Workflow :
  1. Upload fichiers
  2. Cliquer Preprocess → validation stricte + construction stack 22ch
  3. Si OK → bouton "Lancer l'analyse" s'active
  4. Erreurs affichées par slot (cadre rouge)
"""
import os
import tempfile

import numpy as np
import rasterio
import rasterio.io
import streamlit as st

# ─── Définition des slots ────────────────────────────────────────────────────
# (session_key, emoji, label_court, css_tag, tag_txt, obligatoire, kind)
SLOTS = [
    ("up_s1_pre",  "🛰️", "S1 pre",  "uc-sar",  "SAR",  True,  "sar"),
    ("up_s1_post", "🛰️", "S1 post", "uc-sar",  "SAR",  True,  "sar"),
    ("up_s2_post", "🖼️", "S2 post", "uc-opt",  "OPT",  False, "optical"),
    ("up_s2_pre",  "🖼️", "S2 pre",  "uc-opt2", "opt.", False, "optical"),
    ("up_dem",     "⛰️", "DEM",     "uc-dem",  "DEM",  False, "dem"),
]

# Règles de validation strictes
VALIDATION_RULES = {
    "sar":     {"bands_exact": 2,  "min_h": 64,  "min_w": 64},
    "optical": {"bands_min":   6,  "min_h": 64,  "min_w": 64},
    "dem":     {"bands_exact": 1,  "min_h": 64,  "min_w": 64},
}

DEM_FALLBACK = "data/MHIA_Algiers/algiers_dem.tif"


# ─── Validation stricte ──────────────────────────────────────────────────────
def _validate_strict(fobj, kind):
    """
    Valide un fichier raster avec règles strictes.
    Retourne (ok: bool, message: str).
    """
    try:
        fobj.seek(0)
        data = fobj.read()
        fobj.seek(0)
        with rasterio.io.MemoryFile(data) as mf:
            with mf.open() as src:
                n, h, w = src.count, src.height, src.width
                rules = VALIDATION_RULES[kind]

                if h < rules["min_h"] or w < rules["min_w"]:
                    return False, f"Trop petit ({h}×{w} px — min {rules['min_h']}×{rules['min_w']})"

                if "bands_exact" in rules and n != rules["bands_exact"]:
                    return False, f"{n} bande(s) — attendu exactement {rules['bands_exact']}"

                if "bands_min" in rules and n < rules["bands_min"]:
                    return False, f"{n} bande(s) — attendu ≥ {rules['bands_min']}"

                # Vérifier que le fichier est lisible (pas corrompu)
                try:
                    _ = src.read(1)
                except Exception as e:
                    return False, f"Lecture impossible: {str(e)[:40]}"

        return True, "OK"
    except Exception as e:
        return False, f"Illisible: {str(e)[:50]}"


# ─── Lecture sécurisée depuis UploadedFile ───────────────────────────────────
def _read_raster(fobj_or_path, scale=1.0):
    """Lit un raster depuis un UploadedFile ou un chemin disque."""
    if isinstance(fobj_or_path, str):
        with rasterio.open(fobj_or_path) as src:
            arr = src.read().astype(np.float32) * scale
    else:
        fobj_or_path.seek(0)
        data = fobj_or_path.read()
        fobj_or_path.seek(0)
        with rasterio.io.MemoryFile(data) as mf:
            with mf.open() as src:
                arr = src.read().astype(np.float32) * scale
    arr[arr < -9990] = np.nan
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _resize_to(arr, target_h, target_w):
    """Redimensionne un array (C,H,W) à (C,target_h,target_w) par interpolation."""
    from scipy.ndimage import zoom
    _, h, w = arr.shape
    if h == target_h and w == target_w:
        return arr
    zh = target_h / h
    zw = target_w / w
    return zoom(arr, (1, zh, zw), order=1).astype(np.float32)


# ─── Render ──────────────────────────────────────────────────────────────────
def render_upload_section():
    """Affiche les 5 slots upload + bouton Preprocess."""
    errs = st.session_state.get("file_errors", {})
    pp_s = st.session_state.get("preprocess_status", "idle")

    st.markdown(
        '<div class="plain-heading">Upload Earth Observation data</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div style="height:4px;"></div>', unsafe_allow_html=True)

    cols     = st.columns([1, 1, 1, 1, 1, 0.85])
    uploaded = {}

    for col, (key, emoji, lbl, tag, tag_txt, required, kind) in zip(cols[:5], SLOTS):
        err = errs.get(key)
        with col:
            # Label + tag obligatoire/optionnel
            req_badge = (
                '<span style="font-size:9px;color:#ef4444;margin-left:4px;">●</span>'
                if required else
                '<span style="font-size:9px;color:#64748b;margin-left:4px;">○</span>'
            )
            opt_hint = "" if required else (
                '<div style="font-family:var(--mono);font-size:9px;'
                'color:var(--dim2);text-align:center;margin-bottom:2px;"></div>'
            )
            err_html = (
                f'<div style="background:#ef44441a;border:1px solid #ef4444;'
                f'border-radius:4px;padding:3px 6px;font-family:var(--mono);'
                f'font-size:9px;color:#ef4444;margin-top:4px;word-break:break-word;">'
                f'⚠ {err}</div>'
            ) if err else ""

            # Bordure rouge si erreur
            slot_style = (
                "border:1.5px solid #ef4444;border-radius:6px;padding:4px;"
                if err else ""
            )

            st.markdown(
                f'<div style="{slot_style}">'
                f'<div style="text-align:center;margin-bottom:4px;">'
                f'<div class="slot-label" style="justify-content:center;">'
                f'{emoji} {lbl} <span class="uc-tag {tag}">{tag_txt}</span>{req_badge}'
                f'</div>'
                f'{opt_hint}'
                f'{err_html}'
                f'</div>',
                unsafe_allow_html=True,
            )
            uploaded[key] = st.file_uploader(
                lbl,
                type=["tif", "tiff"],
                key=key,
                label_visibility="collapsed",
                accept_multiple_files=False,
            )
            st.markdown("</div>", unsafe_allow_html=True)

    f_s1_pre  = uploaded["up_s1_pre"]
    f_s1_post = uploaded["up_s1_post"]
    f_s2_post = uploaded["up_s2_post"]
    f_s2_pre  = uploaded["up_s2_pre"]
    f_dem     = uploaded["up_dem"]

    s1_ready = f_s1_pre is not None and f_s1_post is not None
    has_s2   = f_s2_post is not None
    has_dem  = f_dem is not None

    # ── Bouton Preprocess ────────────────────────────────────────────────────
    with cols[5]:
        btn_cls = (
            "pp-success" if pp_s == "success" else
            "pp-error"   if pp_s == "error"   else
            "pp-ready"   if s1_ready          else
            "pp-wait"
        )
        btn_lbl = (
            "✅\nStack prêt" if pp_s == "success" else
            "↻\nRetry"      if pp_s == "error"   else
            "⚙️\nPreprocess"
        )
        # Alignement vertical avec les slots
        st.markdown(
            '<div style="margin-top:28px;">',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="{btn_cls}">', unsafe_allow_html=True)
        clicked_pp = st.button(
            btn_lbl,
            key="btn_pp",
            use_container_width=True,
            disabled=not s1_ready,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        # Mode affiché sous le bouton
        if s1_ready:
            mode  = "🌊 Full" if has_s2 else "📡 SAR-only"
            dem_i = "📍 DEM custom" if has_dem else "📍 DEM Algiers↓"
            st.markdown(
                f'<div style="font-family:var(--mono);font-size:9px;'
                f'color:var(--dim);text-align:center;margin-top:4px;">'
                f'{mode}<br>{dem_i}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Déclenchement ────────────────────────────────────────────────────────
    if clicked_pp and s1_ready:
        _run_preprocess(f_s1_pre, f_s1_post, f_s2_post, f_s2_pre, f_dem)


# ─── Preprocess ──────────────────────────────────────────────────────────────
def _run_preprocess(f_s1_pre, f_s1_post, f_s2_post, f_s2_pre, f_dem):
    """
    Validation stricte puis construction du stack 22 canaux.
    Identique au preprocessing des test cases.
    """
    st.session_state["file_errors"]       = {}
    st.session_state["preprocess_status"] = "idle"

    # ── 1. Validation ────────────────────────────────────────────────────────
    checks = [
        ("up_s1_pre",  f_s1_pre,  "sar"),
        ("up_s1_post", f_s1_post, "sar"),
    ]
    if f_s2_post is not None:
        checks.append(("up_s2_post", f_s2_post, "optical"))
    if f_s2_pre is not None:
        checks.append(("up_s2_pre", f_s2_pre, "optical"))
    if f_dem is not None:
        checks.append(("up_dem", f_dem, "dem"))

    errs = {}
    with st.spinner("Validation des fichiers…"):
        for key, fobj, kind in checks:
            ok, msg = _validate_strict(fobj, kind)
            if not ok:
                errs[key] = msg

    if errs:
        st.session_state["file_errors"]       = errs
        st.session_state["preprocess_status"] = "error"
        # Afficher les erreurs clairement
        for key, msg in errs.items():
            label = next(s[2] for s in SLOTS if s[0] == key)
            st.error(f"**{label}** : {msg}")
        st.rerun()
        return

    # ── 2. Construction du stack ─────────────────────────────────────────────
    try:
        from src.data.preprocess_algiers import build_stack, DELTA_CHANNELS, normalize

        with st.spinner("Construction du stack 22 canaux…"):

            # Lecture S1
            s1_pre  = _read_raster(f_s1_pre)
            s1_post = _read_raster(f_s1_post)
            H, W    = s1_pre.shape[1], s1_pre.shape[2]

            # Lecture S2 (optionnel)
            if f_s2_post is not None:
                s2_post = _read_raster(f_s2_post, scale=1 / 1e4)
                # Redimensionner si résolution différente de S1
                if s2_post.shape[1] != H or s2_post.shape[2] != W:
                    s2_post = _resize_to(s2_post, H, W)
                s2_pre = (
                    _read_raster(f_s2_pre, scale=1 / 1e4)
                    if f_s2_pre is not None
                    else s2_post.copy()
                )
                if s2_pre.shape[1] != H or s2_pre.shape[2] != W:
                    s2_pre = _resize_to(s2_pre, H, W)
                mode = "Full (S1+S2)"
            else:
                # SAR-only : canaux optiques à zéro
                s2_post = np.zeros((6, H, W), dtype=np.float32)
                s2_pre  = np.zeros((6, H, W), dtype=np.float32)
                mode    = "SAR-only"

            # Lecture DEM (optionnel)
            if f_dem is not None:
                dem = _read_raster(f_dem)[0]
                if dem.shape[0] != H or dem.shape[1] != W:
                    from scipy.ndimage import zoom
                    dem = zoom(dem, (H / dem.shape[0], W / dem.shape[1]), order=1).astype(np.float32)
                dem_src = "custom"
            elif os.path.exists(DEM_FALLBACK):
                dem = _read_raster(DEM_FALLBACK)[0]
                if dem.shape[0] != H or dem.shape[1] != W:
                    from scipy.ndimage import zoom
                    dem = zoom(dem, (H / dem.shape[0], W / dem.shape[1]), order=1).astype(np.float32)
                dem_src = "Algiers fallback"
            else:
                dem     = np.zeros((H, W), dtype=np.float32)
                dem_src = "zeros (DEM manquant)"

            # Construction stack 22ch
            stack   = build_stack(s1_pre, s1_post, s2_pre, s2_post, dem)
            _, sH, sW = stack.shape

        # ── 3. Découpage en patches + normalisation ───────────────────────
        with st.spinner(f"Découpage patches 128×128 (stride 64)…"):
            PATCH = 128
            STRIDE = 64
            pc, cc = [], []

            for r in range(0, sH - PATCH + 1, STRIDE):
                for c in range(0, sW - PATCH + 1, STRIDE):
                    patch = stack[:, r:r + PATCH, c:c + PATCH].copy()

                    # Normalisation identique au preprocessing test cases
                    norm = np.zeros_like(patch)
                    for ch in range(22):
                        norm[ch] = normalize(patch[ch], is_delta=(ch in DELTA_CHANNELS))

                    norm = np.nan_to_num(norm, nan=0.0, posinf=3.0, neginf=-3.0)
                    pc.append(norm)
                    cc.append((r, c))

            patches = np.array(pc, dtype=np.float32)
            coords  = np.array(cc)

        # ── 4. Stocker dans session_state ────────────────────────────────
        st.session_state["custom_patches"]    = patches
        st.session_state["custom_coords"]     = coords
        st.session_state["custom_shape"]      = (sH, sW)
        st.session_state["custom_mode"]       = mode
        st.session_state["custom_dem_src"]    = dem_src
        st.session_state["custom_ready"]      = True
        st.session_state["preprocess_status"] = "success"
        st.session_state["file_errors"]       = {}

        # Stocker le geo_ref pour le geocoding (utilise DEM/S1 custom)
        # On sauvegarde le transform depuis S1 post pour le geocoding
        try:
            f_s1_post.seek(0)
            raw = f_s1_post.read()
            f_s1_post.seek(0)
            with rasterio.io.MemoryFile(raw) as mf:
                with mf.open() as src:
                    st.session_state["custom_transform"] = src.transform
                    st.session_state["custom_epsg"]      = src.crs.to_epsg() if src.crs else 32631
        except Exception:
            st.session_state["custom_transform"] = None
            st.session_state["custom_epsg"]      = 32631

        st.success(
            f"✅ {len(patches):,} patches · Stack {stack.shape} · "
            f"Mode : {mode} · DEM : {dem_src}"
        )

    except Exception as e:
        import traceback
        st.session_state["preprocess_status"] = "error"
        st.error(f"Preprocess échoué : {e}")
        st.code(traceback.format_exc(), language="python")

    st.rerun()