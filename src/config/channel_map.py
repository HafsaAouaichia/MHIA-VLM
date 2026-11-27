# Stack 22 canaux — Table 13 du mémoire
CHANNELS = [
    # idx  nom                groupe
    (0,  "VV_post",           "SAR"),
    (1,  "VH_post",           "SAR"),
    (2,  "VV_VH_ratio",       "SAR"),
    (3,  "delta_VV",          "SAR_change"),
    (4,  "delta_VH",          "SAR_change"),
    (5,  "B2_blue",           "optical"),
    (6,  "B3_green",          "optical"),
    (7,  "B4_red",            "optical"),
    (8,  "B8_nir",            "optical"),
    (9,  "B11_swir1",         "optical"),
    (10, "B12_swir2",         "optical"),
    (11, "NDWI",              "index"),
    (12, "MNDWI",             "index"),
    (13, "NDVI",              "index"),
    (14, "BSI",               "index"),
    (15, "delta_NDWI",        "optical_change"),
    (16, "delta_NDVI",        "optical_change"),
    (17, "delta_BSI",         "optical_change"),
    (18, "slope",             "terrain"),
    (19, "TWI",               "terrain"),
    (20, "flow_accumulation", "terrain"),
    (21, "curvature",         "terrain"),
]

OPTICAL_IDX = [c[0] for c in CHANNELS if c[2] in ("optical","index","optical_change")]
SAR_IDX     = [c[0] for c in CHANNELS if c[2] in ("SAR","SAR_change")]
TERRAIN_IDX = [c[0] for c in CHANNELS if c[2] == "terrain"]