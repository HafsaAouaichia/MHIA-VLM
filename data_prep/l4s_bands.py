import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import glob, sys
import numpy as np, h5py
root = sys.argv[1] if len(sys.argv) > 1 else r"data\landslide4sense"
fs = sorted(glob.glob(os.path.join(root, "images", "test", "image_*.h5")))[:30]
A = []
for f in fs:
    with h5py.File(f, "r") as h:
        k = list(h.keys())[0]; A.append(h[k][...])
A = np.stack(A)
print("forme", A.shape, "dtype", A.dtype)
for b in range(A.shape[-1]):
    x = A[..., b]
    print(f"bande {b:2d}  min {x.min():10.3f}  moy {x.mean():10.3f}  max {x.max():10.3f}  std {x.std():9.3f}")
dem = A[..., -1].astype(np.float64)
for sp in (10.0, 30.0):
    gy, gx = np.gradient(dem[0], sp)
    print(f"pente calculee depuis la derniere bande, pas {sp:.0f} m : moyenne {np.degrees(np.arctan(np.hypot(gx, gy))).mean():.2f} deg")
