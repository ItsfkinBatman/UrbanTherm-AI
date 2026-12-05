from pystac_client import Client

print("Connecting to satellite data server...")

catalog = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

search = catalog.search(
    collections=["landsat-c2-l2"],
    bbox=[77.25, 23.10, 77.55, 23.40],
    datetime="2026-04-01/2026-06-15",
    query={"eo:cloud_cover": {"lt": 20}}
)

items = [
    item for item in search.items()
    if item.properties.get("platform") in ["landsat-8", "landsat-9"]
    and "lwir11" in item.assets
]

items.sort(key=lambda item: item.properties["eo:cloud_cover"])

print(f"Total satellite images found: {len(items)}")

for item in items[:5]:
    print("----------------------------")
    print("Satellite:", item.properties["platform"])
    print("Date:", item.datetime)
    print("Cloud Cover:", item.properties["eo:cloud_cover"], "%")
    print("Image ID:", item.id)