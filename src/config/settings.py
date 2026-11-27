from pathlib import Path

ROOT = Path(__file__).parent.parent.parent

CFG = {
    # ── Checkpoints ──────────────────────────────────────
    "ckpt_flood"      : ROOT / "checkpoints/best_segformer_22ch.pth",
    "ckpt_landslide"  : ROOT / "outputs/best_segformer_landslide_dropout.pt",
    "ckpt_pinn_flood" : ROOT / "checkpoints/pinn_swe_best.pt",
    "ckpt_pinn_land"  : ROOT / "checkpoints/pinn_landslide_best.pt",

    # ── Pipeline ─────────────────────────────────────────
    "patch_size"      : 128,
    "stride"          : 64,
    "n_channels"      : 22,
    "flood_threshold" : 0.5,
    "land_threshold"  : 0.5,
    "min_area_px"     : 200,

    # ── Désambiguïsation ─────────────────────────────────
    "slope_flood_max" : 5.0,
    "slope_land_min"  : 15.0,
    "twi_flood_min"   : 7.0,
    "hmax_flood_confirm" : 0.3,
    "fs_land_confirm"    : 1.5,

    # ── Modality dropout ─────────────────────────────────
    "optical_channels"     : list(range(5, 18)),
    "conf_sar_penalty"     : 0.68,   # flood
    "conf_sar_penalty_land": 0.55,   # landslide

    # ── GEE ──────────────────────────────────────────────
    "gee_project"     : "pfe2026-485013",

    # ── Historique ───────────────────────────────────────
    "history_file"    : ROOT / "outputs/history.json",
}