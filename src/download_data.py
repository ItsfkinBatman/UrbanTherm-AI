
from pathlib import Path
import json
import rasterio
import planetary_computer as pc

from pystac_client import Client
from shapely.geometry import shape, box
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

bbox = [77.25, 23.10, 77.55, 23.40]

catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

bands = {
    "red": "red",
    "nir08": "nir",
    "swir16": "swir",
    "lwir11": "thermal",
    "qa_pixel": "qa_pixel",
    "qa_radsat": "qa_radsat"
}

search = catalog.search(
    collections=["landsat-c2-l2"],
    bbox=bbox,
    datetime="2026-04-01/2026-06-15",
    query={"eo:cloud_cover": {"lt": 20}}
)

items = [
    item for item in search.items()
    if item.properties.get("platform") in ["landsat-8", "landsat-9"]
    and all(band in item.assets for band in bands)
    and shape(item.geometry).covers(box(*bbox))
]

if not items:
    raise RuntimeError("No suitable full-coverage image found.")

items.sort(key=lambda x: x.properties["eo:cloud_cover"])
item = items[0]
signed_item = pc.sign(item)

print("Selected image:", item.id)
print("Date:", item.datetime)

output = Path("data/raw")
output.mkdir(parents=True, exist_ok=True)

for band, name in bands.items():
    print(f"Downloading {name}...")

    url = signed_item.assets[band].href

    with rasterio.open(url) as src:
        bounds = transform_bounds(
            "EPSG:4326", src.crs, *bbox
        )

        window = from_bounds(
            *bounds, transform=src.transform
        ).round_offsets().round_lengths()

        data = src.read(1, window=window)

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            transform=src.window_transform(window),
            count=1,
            compress="deflate"
        )

        with rasterio.open(
            output / f"{name}.tif", "w", **profile
        ) as dst:
            dst.write(data, 1)

    print(f"{name}.tif saved!")

metadata = {
    "image_id": item.id,
    "date": str(item.datetime),
    "satellite": item.properties["platform"],
    "cloud_cover": item.properties["eo:cloud_cover"],
    "bbox": bbox
}

(output / "metadata.json").write_text(
    json.dumps(metadata, indent=4)
)

print("ALL SATELLITE DATA DOWNLOADED!")
