"""Valeurs de reference des modeles deployes (mesurees, voir l'article). A mettre a jour si un checkpoint change.
Source : jeux de test Sen1Floods11 (90 tuiles) et Landslide4Sense (partition officielle, 800 patches), 3 graines."""
FLOOD_MODEL = "SegFormer-B2, 22 canaux, modality dropout"
FLOOD_IOU_FULL = 0.753          # entree complete (moyenne de 3 graines)
FLOOD_IOU_SAR_ONLY = 0.499      # canaux optiques mis a zero
FLOOD_ECE = 0.0209              # checkpoint deploye, pixels, 15 classes
LANDSLIDE_MODEL = "SegFormer-B2, 22 canaux (couche d'entree adaptee)"
LANDSLIDE_IOU_OFFICIAL = 0.401  # partition officielle Landslide4Sense
LANDSLIDE_IOU_RANDOM = 0.536    # decoupage aleatoire 70/15/15
LANDSLIDE_ECE = 0.0113
PINN_FLOOD_REL_L2 = 0.0079      # onde cinematique vs solution analytique (mediane, 200 jeux de parametres)
PINN_LAND_REL_L2 = 0.0033       # consolidation vs serie de Fourier
