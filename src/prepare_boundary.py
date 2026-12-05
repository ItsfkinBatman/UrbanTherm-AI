
import geopandas as gpd
from pathlib import Path
from shapely.ops import unary_union

folder = Path("data/boundary")

wards = gpd.read_file(
    folder / "bhopal_wards.geojson",
    engine="pyogrio",
    on_invalid="fix"
)

wards = wards.to_crs("EPSG:4326")
wards.geometry = wards.geometry.make_valid()

def polygon_parts(geom):
    if geom is None or geom.is_empty:
        return []

    if geom.geom_type == "Polygon":
        return [geom]

    if hasattr(geom, "geoms"):
        return [
            polygon
            for part in geom.geoms
            for polygon in polygon_parts(part)
        ]

    return []

wards.geometry = wards.geometry.apply(
    lambda geom: unary_union(polygon_parts(geom))
)

if wards.geometry.is_empty.any():
    raise ValueError("Some ward geometries are empty.")

if not wards.is_valid.all():
    raise ValueError("Invalid geometries remain.")

wards.to_file(
    folder / "bhopal_wards_clean.geojson",
    driver="GeoJSON"
)

city = gpd.GeoDataFrame(
    {"name": ["Bhopal Municipal Area"]},
    geometry=[wards.geometry.union_all()],
    crs="EPSG:4326"
)

if not city.is_valid.all():
    raise ValueError("Combined boundary is invalid.")

city.to_file(
    folder / "bhopal_city.geojson",
    driver="GeoJSON"
)

print("Total features:", len(wards))
print("Invalid geometries:", (~wards.is_valid).sum())
print("City boundary saved successfully!")
print("BOUNDARY PREPARATION COMPLETE!")
