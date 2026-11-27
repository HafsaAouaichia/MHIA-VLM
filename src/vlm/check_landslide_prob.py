# check_landslide_prob.py
import numpy as np
import rasterio

# Charger la probabilité landslide
with rasterio.open("outputs/algiers/algiers_landslide_prob.tif") as src:
    prob = src.read(1)

print(f"Probabilité landslide - stats globales:")
print(f"  Min: {prob.min():.6f}")
print(f"  Max: {prob.max():.6f}")
print(f"  Mean: {prob.mean():.6f}")
print(f"  Std: {prob.std():.6f}")
print(f"  Percentiles:")
for p in [50, 75, 90, 95, 99]:
    val = np.percentile(prob, p)
    print(f"    {p}%: {val:.6f}")