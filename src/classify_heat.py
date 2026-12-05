
from pathlib import Path
import numpy as np
import rasterio

PROCESSED = Path("data/city")

with rasterio.open(PROCESSED / "lst.tif") as src:
    lst = src.read(1)
    profile = src.profile.copy()

valid = np.isfinite(lst)

if not valid.any():
    raise ValueError("No valid temperature data found.")

# Calculate temperature quartiles
q1, q2, q3 = np.percentile(
    lst[valid], [25, 50, 75]
)

# Classify heat zones
hotspots = np.full(
    lst.shape, np.nan, dtype="float32"
)

hotspots[valid & (lst <= q1)] = 1
hotspots[valid & (lst > q1) & (lst <= q2)] = 2
hotspots[valid & (lst > q2) & (lst <= q3)] = 3
hotspots[valid & (lst > q3)] = 4

profile.update(
    dtype="float32",
    nodata=np.nan,
    compress="deflate"
)

with rasterio.open(
    PROCESSED / "hotspots.tif", "w", **profile
) as dst:
    dst.write(hotspots, 1)

print("----- HEAT HOTSPOT ANALYSIS -----")

print(f"Low Heat: Up to {q1:.2f} C")
print(f"Moderate Heat: {q1:.2f} - {q2:.2f} C")
print(f"High Heat: {q2:.2f} - {q3:.2f} C")
print(f"Very High Heat: Above {q3:.2f} C")

labels = [
    "Low Heat",
    "Moderate Heat",
    "High Heat",
    "Very High Heat"
]

for i, label in enumerate(labels, start=1):
    count = np.sum(hotspots == i)
    percentage = count / np.sum(valid) * 100
    print(f"{label}: {percentage:.2f}%")

print("HOTSPOT CLASSIFICATION COMPLETE!")
