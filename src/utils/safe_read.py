# Correction bug ch15-17 (documenté mémoire §5.6)
import numpy as np

def safe_read(arr: np.ndarray) -> np.ndarray:
    """Remplace NaN/Inf, clip à [-5,5] après z-score canal par canal."""
    out = np.zeros_like(arr, dtype=np.float32)
    for c in range(arr.shape[-1]):
        ch = arr[..., c].copy().astype(np.float32)
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        mask = np.isfinite(ch)
        if mask.sum() < 10:
            out[..., c] = 0.0
            continue
        mu, sig = ch[mask].mean(), ch[mask].std() + 1e-8
        ch = np.clip((ch - mu) / sig, -5.0, 5.0)
        out[..., c] = ch
    return out