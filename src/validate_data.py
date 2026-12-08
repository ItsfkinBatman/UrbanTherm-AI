
from pathlib import Path
import rasterio
import numpy as np

folder = Path("data/city")
datasets = {}

with rasterio.open(folder / "lst.tif") as src:
    reference = (src.shape, src.crs, src.transform)

for name in ["lst", "ndvi", "ndbi", "hotspots"]:
    with rasterio.open(folder / f"{name}.tif") as src:

        assert (src.shape, src.crs, src.transform) == reference

        data = src.read(1)
        assert np.isfinite(data).any()

        datasets[name] = data
        print(f"PASS: {name} data and spatial alignment")

for name in ["ndvi", "ndbi"]:
    data = datasets[name]
    valid = data[np.isfinite(data)]

    assert np.all((valid >= -1) & (valid <= 1))
    print(f"PASS: {name} value range")

lst = datasets["lst"]
hotspots = datasets["hotspots"]

valid = np.isfinite(lst)

assert np.array_equal(valid, np.isfinite(hotspots))

q1, q2, q3 = np.percentile(lst[valid], [25, 50, 75])

expected = np.digitize(
    lst[valid], [q1, q2, q3], right=True
) + 1

assert np.array_equal(hotspots[valid], expected)

print("PASS: Hotspot classification")
print("PASS: Valid pixel consistency")

print("\nALL DATA VALIDATION CHECKS PASSED!")

