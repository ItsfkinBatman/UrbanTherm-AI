
from pathlib import Path
import numpy as np
import rasterio

RAW = Path("data/raw")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Processing satellite data...")

with rasterio.open(RAW / "thermal.tif") as src:
    profile = src.profile.copy()

def read_band(name):
    with rasterio.open(RAW / f"{name}.tif") as src:
        if (
            src.crs != profile["crs"]
            or src.transform != profile["transform"]
            or src.width != profile["width"]
            or src.height != profile["height"]
        ):
            raise ValueError(f"Grid mismatch: {name}")

        return src.read(1)

red_dn = read_band("red")
nir_dn = read_band("nir")
swir_dn = read_band("swir")
thermal = read_band("thermal")
qa = read_band("qa_pixel")
saturation = read_band("qa_radsat")

# Remove clouds, shadows, snow and invalid pixels
valid = (qa & 63) == 0

# Exclude water bodies and saturated pixels
valid &= (qa & 128) == 0
valid &= saturation == 0

valid &= (
    (red_dn > 0)
    & (nir_dn > 0)
    & (swir_dn > 0)
    & (thermal > 0)
)

# Convert satellite values into surface reflectance
red = red_dn.astype("float32") * 0.0000275 - 0.2
nir = nir_dn.astype("float32") * 0.0000275 - 0.2
swir = swir_dn.astype("float32") * 0.0000275 - 0.2

# Calculate Land Surface Temperature in Celsius
lst = thermal.astype("float32") * 0.00341802 + 149.0 - 273.15

def calculate_index(a, b):
    result = np.full(a.shape, np.nan, dtype="float32")

    mask = (
        valid
        & (a >= 0) & (a <= 1)
        & (b >= 0) & (b <= 1)
        & (np.abs(a + b) > 0.000001)
    )

    np.divide(a - b, a + b, out=result, where=mask)

    return result

# Calculate vegetation and built-up indices
ndvi = calculate_index(nir, red)
ndbi = calculate_index(swir, nir)

lst[~valid] = np.nan

profile.update(
    dtype="float32",
    nodata=np.nan,
    count=1,
    compress="deflate"
)

def save_raster(name, data):
    with rasterio.open(
        OUTPUT / f"{name}.tif", "w", **profile
    ) as dst:
        dst.write(data.astype("float32"), 1)

    print(f"{name}.tif saved successfully!")

if not np.isfinite(lst).any():
    raise ValueError("No valid land temperature pixels.")

save_raster("lst", lst)
save_raster("ndvi", ndvi)
save_raster("ndbi", ndbi)

print("\n----- ANALYSIS RESULTS -----")
print(f"Minimum Temperature: {np.nanmin(lst):.2f} C")
print(f"Maximum Temperature: {np.nanmax(lst):.2f} C")
print(f"Average Temperature: {np.nanmean(lst):.2f} C")
print(f"Average NDVI: {np.nanmean(ndvi):.3f}")
print(f"Average NDBI: {np.nanmean(ndbi):.3f}")
print("\nDATA PROCESSING COMPLETE!")
