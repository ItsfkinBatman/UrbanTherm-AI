
from pathlib import Path
import geopandas as gpd
import rasterio
import numpy as np
from rasterio.mask import mask

PROCESSED = Path("data/processed")
OUTPUT = Path("data/city")

OUTPUT.mkdir(parents=True, exist_ok=True)

city = gpd.read_file(
    "data/boundary/bhopal_city.geojson"
)

for name in ["lst", "ndvi", "ndbi"]:

    with rasterio.open(
        PROCESSED / f"{name}.tif"
    ) as src:

        boundary = city.to_crs(src.crs)

        clipped, transform = mask(
            src,
            boundary.geometry,
            crop=True,
            nodata=np.nan
        )

        profile = src.profile.copy()

        profile.update(
            height=clipped.shape[1],
            width=clipped.shape[2],
            transform=transform,
            nodata=np.nan,
            compress="deflate"
        )

        with rasterio.open(
            OUTPUT / f"{name}.tif",
            "w",
            **profile
        ) as dst:
            dst.write(clipped)

    print(f"{name}.tif clipped successfully!")

with rasterio.open(OUTPUT / "lst.tif") as src:
    lst = src.read(1)

print("\n--- BHOPAL MUNICIPAL AREA RESULTS ---")

print(f"Minimum Temperature: {np.nanmin(lst):.2f} C")
print(f"Maximum Temperature: {np.nanmax(lst):.2f} C")
print(f"Average Temperature: {np.nanmean(lst):.2f} C")
print(f"Valid Pixels: {np.isfinite(lst).sum():,}")

print("\nCITY BOUNDARY CLIPPING COMPLETE!")
