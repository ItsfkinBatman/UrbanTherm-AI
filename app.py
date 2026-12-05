
import streamlit as st
import rasterio
import numpy as np
import pandas as pd
import folium
import matplotlib as mpl

from pathlib import Path
from branca.colormap import LinearColormap
from streamlit_folium import st_folium
from rasterio.transform import array_bounds
from rasterio.warp import (
    calculate_default_transform,
    reproject,
    transform_bounds,
    Resampling
)

st.set_page_config(
    page_title="UrbanTherm AI",
    page_icon="🌍",
    layout="wide"
)

PROCESSED = Path("data/city")

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #0D1726;
    border-right: 1px solid #263449;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg, #131F30, #17283B
    );
    border: 1px solid #263449;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 20px #00000020;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
    font-weight: 700;
}

h1 {
    color: #2DD4BF !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E2E8F0 !important;
}

.stButton button,
.stDownloadButton button {
    border-radius: 10px;
    border: 1px solid #2DD4BF;
    font-weight: 600;
}

iframe {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)


ZONE_COLORS = [
    "#22c55e", "#eab308",
    "#f97316", "#dc2626"
]

def read_raster(name):
    with rasterio.open(PROCESSED / f"{name}.tif") as src:
        return src.read(1)

def normalize(data):
    result = np.full(data.shape, np.nan, dtype="float32")
    valid = np.isfinite(data)

    if not valid.any():
        return result

    low = np.min(data[valid])
    high = np.max(data[valid])

    if high == low:
        result[valid] = 0
    else:
        result[valid] = (data[valid] - low) / (high - low)

    return result

def plot_map(data, title, cmap, categorical=False):

    with rasterio.open(PROCESSED / "lst.tif") as src:

        transform, width, height = calculate_default_transform(
            src.crs, "EPSG:3857",
            src.width, src.height, *src.bounds
        )

        projected = np.full(
            (height, width), np.nan, dtype="float32"
        )

        reproject(
            source=data,
            destination=projected,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=transform,
            dst_crs="EPSG:3857",
            dst_nodata=np.nan,
            resampling=Resampling.nearest
        )

    west, south, east, north = transform_bounds(
        "EPSG:3857", "EPSG:4326",
        *array_bounds(height, width, transform)
    )

    valid = np.isfinite(projected)

    if not valid.any():
        st.warning("No valid data available.")
        return

    if categorical:
        colors = mpl.colors.ListedColormap(ZONE_COLORS)
        vmin, vmax = 0.5, 4.5
    else:
        colors = mpl.colormaps[cmap]
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))

        if vmax == vmin:
            vmax = vmin + 0.000001

    norm = mpl.colors.Normalize(
        vmin=vmin, vmax=vmax, clip=True
    )

    rgba = colors(norm(projected))
    rgba[~valid] = 0

    image = (rgba * 255).astype("uint8")

    opacity = st.slider(
        "Satellite Layer Opacity",
        0.0, 1.0, 0.70
    )

    m = folium.Map(
        location=[23.25, 77.40],
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True
    )

    folium.raster_layers.ImageOverlay(
        image=image,
        bounds=[[south, west], [north, east]],
        name=title,
        opacity=opacity,
        mercator_project=False
    ).add_to(m)

    if not categorical:
        LinearColormap(
            colors=[
                mpl.colors.to_hex(colors(x))
                for x in np.linspace(0, 1, 10)
            ],
            vmin=vmin,
            vmax=vmax,
            caption=title
        ).add_to(m)

    folium.LayerControl().add_to(m)

    m.fit_bounds([[south, west], [north, east]])

    st_folium(
        m,
        height=550,
        use_container_width=True,
        returned_objects=[]
    )

    st.caption(
        "Landsat 8 | 26 May 2026 | "
        "Approximate Bhopal study area"
    )

# Load satellite data

lst = read_raster("lst")
ndvi = read_raster("ndvi")
ndbi = read_raster("ndbi")
hotspots = read_raster("hotspots")

cooling_priority = (
    normalize(lst)
    + normalize(ndbi)
    + (1 - normalize(ndvi))
) / 3

st.title("🌍 UrbanTherm AI")
st.subheader("Urban Heat Mapping System")
st.write("Study Area: Bhopal, Madhya Pradesh")


st.sidebar.markdown("# 🌍 UrbanTherm AI")
st.sidebar.caption("Environmental Intelligence Platform")

st.sidebar.divider()

st.sidebar.caption("WORKSPACE")

navigation = {
    "Overview": "📊 Overview Dashboard",
    "Heat Map": "🌡️ Heat Mapping",
    "Vegetation Analysis": "🌿 Vegetation Analysis",
    "Built-up Analysis": "🏙️ Built-up Analysis",
    "Hotspot Classification": "🔥 Heat Hotspots",
    "Cooling Priority": "🎯 Cooling Priority",
    "Statistical Analysis": "📈 Statistical Analysis"
}

menu = st.sidebar.radio(
    "Navigation",
    list(navigation.keys()),
    format_func=lambda x: navigation[x],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.caption("STUDY AREA")
st.sidebar.markdown("📍 Bhopal, Madhya Pradesh")

st.sidebar.caption("SATELLITE OBSERVATION")
st.sidebar.markdown("🛰️ Landsat 8")
st.sidebar.markdown("📅 26 May 2026")

st.sidebar.success("Satellite Data Loaded")

st.sidebar.divider()

st.sidebar.caption("DEVELOPED BY")
st.sidebar.markdown("**Team UrbanTherm AI**")
st.sidebar.caption("OIST, Bhopal")
st.sidebar.caption("CSE – Data Science")
st.sidebar.caption("Academic Session 2026–27")



if menu == "Overview":

    import plotly.express as px
    import json

    metadata = json.loads(
        Path("data/raw/metadata.json").read_text()
    )

    st.header("Environmental Intelligence Dashboard")

    st.caption(
        "BHOPAL MUNICIPAL AREA | SATELLITE ANALYTICS"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "🌡️ Average Surface Temperature",
        f"{np.nanmean(lst):.2f} °C"
    )

    c2.metric(
        "🔥 Maximum Surface Temperature",
        f"{np.nanmax(lst):.2f} °C"
    )

    c3.metric(
        "❄️ Minimum Surface Temperature",
        f"{np.nanmin(lst):.2f} °C"
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "🌿 Average NDVI",
        f"{np.nanmean(ndvi):.3f}"
    )

    c5.metric(
        "🏙️ Average NDBI",
        f"{np.nanmean(ndbi):.3f}"
    )

    c6.metric(
        "🛰️ Valid Temperature Pixels",
        f"{np.isfinite(lst).sum():,}"
    )

    st.divider()

    st.subheader("Geospatial Heat Intelligence")

    plot_map(
        lst,
        "Land Surface Temperature (°C)",
        "YlOrRd"
    )

    st.subheader("Temperature Distribution")

    valid_temp = lst[np.isfinite(lst)]

    counts, edges = np.histogram(
        valid_temp, bins=40
    )

    fig = px.bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts,
        labels={
            "x": "Surface Temperature (°C)",
            "y": "Pixel Count"
        },
        color_discrete_sequence=["#2DD4BF"]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131F30",
        plot_bgcolor="#131F30",
        height=350,
        margin=dict(l=20, r=20, t=20, b=20)
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Environmental Insights")

    valid = (
        np.isfinite(lst)
        & np.isfinite(ndvi)
        & np.isfinite(ndbi)
    )

    if valid.sum() > 1:

        vegetation_corr = np.corrcoef(
            lst[valid], ndvi[valid]
        )[0, 1]

        builtup_corr = np.corrcoef(
            lst[valid], ndbi[valid]
        )[0, 1]

        a, b = st.columns(2)

        a.metric(
            "Temperature–Vegetation Correlation",
            f"{vegetation_corr:.3f}"
        )

        b.metric(
            "Temperature–NDBI Correlation",
            f"{builtup_corr:.3f}"
        )

        if vegetation_corr < 0:
            st.success(
                "Higher vegetation index is associated "
                "with lower surface temperatures."
            )

        if builtup_corr > 0:
            st.warning(
                "Higher built-up index is associated "
                "with higher surface temperatures."
            )

    st.divider()

    st.subheader("Satellite Data Information")

    st.table(pd.DataFrame({
        "Parameter": [
            "Satellite",
            "Observation Date",
            "Scene Cloud Coverage",
            "Data Source",
            "Study Area",
            "Analysis Method"
        ],
        "Details": [
            metadata["satellite"].upper(),
            metadata["date"][:10],
            f'{metadata["cloud_cover"]}%',
            "USGS Landsat Collection 2 Level-2",
            "Bhopal Municipal Boundary",
            "Geospatial and Statistical Analysis"
        ]
    }))

    st.caption(
        "Historical satellite observation, not live weather. "
        "Correlations do not establish causation. "
        "Municipal boundary currency is not independently verified."
    )

elif menu == "Heat Map":

    st.header("Land Surface Temperature")
    plot_map(lst, "Surface Temperature (°C)", "YlOrRd")

elif menu == "Vegetation Analysis":

    st.header("Vegetation Analysis (NDVI)")
    plot_map(ndvi, "NDVI", "YlGn")

elif menu == "Built-up Analysis":

    st.header("Built-up Analysis (NDBI)")
    plot_map(ndbi, "NDBI", "OrRd")
    st.caption("High NDBI can also represent dry bare soil.")

elif menu == "Hotspot Classification":

    st.header("Urban Heat Hotspot Classification")

    valid = np.isfinite(lst)

    q1, q2, q3 = np.percentile(
        lst[valid], [25, 50, 75]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🟢 Low Heat", f"≤ {q1:.2f} °C")
    c2.metric("🟡 Moderate Heat", f"{q1:.2f}–{q2:.2f} °C")
    c3.metric("🟠 High Heat", f"{q2:.2f}–{q3:.2f} °C")
    c4.metric("🔴 Very High Heat", f"> {q3:.2f} °C")

    st.markdown(
        "🟢 Low | 🟡 Moderate | 🟠 High | 🔴 Very High"
    )

    plot_map(
        hotspots,
        "Heat Hotspot Zones",
        None,
        categorical=True
    )

    labels = [
        "Low Heat",
        "Moderate Heat",
        "High Heat",
        "Very High Heat"
    ]

    total = np.isfinite(hotspots).sum()

    percentages = [
        np.sum(hotspots == i) / total * 100
        for i in range(1, 5)
    ]

    table = pd.DataFrame({
        "Heat Zone": labels,
        "Valid Land Pixels (%)": np.round(percentages, 2)
    })

    st.subheader("Heat Zone Distribution")
    st.dataframe(table, hide_index=True)

    st.info(
        "Heat zones are classified using temperature "
        "quartiles, not official heat-health thresholds."
    )


elif menu == "Cooling Priority":

    st.header("Urban Cooling Recommendation System")

    valid = (
        np.isfinite(lst)
        & np.isfinite(ndvi)
        & np.isfinite(ndbi)
    )

    if not valid.any():
        st.warning("No valid data available.")
        st.stop()

    # Calculate priority thresholds
    heat_threshold = np.nanpercentile(lst, 75)
    vegetation_threshold = np.percentile(ndvi[valid], 25)

    high_heat = lst > heat_threshold
    low_vegetation = ndvi <= vegetation_threshold

    priority = np.full(
        lst.shape, np.nan, dtype="float32"
    )

    priority[valid] = 1

    priority[valid & low_vegetation] = 2
    priority[valid & high_heat] = 3

    priority[
        valid & high_heat & low_vegetation
    ] = 4

    critical = priority == 4

    critical_count = int(critical.sum())
    total = int(valid.sum())
    critical_pct = critical_count / total * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Highest Priority Pixels",
        f"{critical_count:,}"
    )

    c2.metric(
        "Highest Priority Share",
        f"{critical_pct:.2f}%"
    )

    c3.metric(
        "High Heat Threshold",
        f"{heat_threshold:.2f} °C"
    )

    st.markdown(
        "🟢 Low Priority | 🟡 Vegetation Priority | "
        "🟠 Heat Priority | 🔴 Highest Priority"
    )

    plot_map(
        priority,
        "Cooling Priority Zones",
        None,
        categorical=True
    )

    labels = [
        "Low Priority",
        "Vegetation Priority",
        "Heat Priority",
        "Highest Priority"
    ]

    counts = [
        int(np.sum(priority == i))
        for i in range(1, 5)
    ]

    table = pd.DataFrame({
        "Priority Zone": labels,
        "Pixel Count": counts,
        "Percentage": [
            round(count / total * 100, 2)
            for count in counts
        ]
    })

    st.subheader("Priority Zone Distribution")
    st.dataframe(table, hide_index=True)

    st.subheader("Highest Priority Area Analysis")

    if critical_count > 0:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Surface Temperature",
            f"{np.mean(lst[critical]):.2f} °C"
        )

        c2.metric(
            "Average NDVI",
            f"{np.mean(ndvi[critical]):.3f}"
        )

        c3.metric(
            "Average NDBI",
            f"{np.mean(ndbi[critical]):.3f}"
        )

    st.subheader("Suggested Cooling Interventions")

    st.markdown("""
    - Assess suitable locations for tree plantation.
    - Evaluate opportunities for urban green spaces.
    - Consider cool roofs in suitable built-up areas.
    - Explore shaded pedestrian infrastructure.
    - Conduct field surveys before implementation.
    """)

    st.caption(
        f"Low vegetation threshold: NDVI "
        f"<= {vegetation_threshold:.3f}"
    )

    st.warning(
        "These are relative, rule-based screening zones "
        "for planning purposes. Field verification and "
        "land-use assessment are required."
    )

    st.download_button(
        "Download Priority Analysis Report (CSV)",
        table.to_csv(index=False),
        file_name="urbantherm_priority_report.csv",
        mime="text/csv"
    )


elif menu == "Statistical Analysis":

    import plotly.express as px

    st.header("Statistical & Correlation Analysis")

    valid = (
        np.isfinite(lst)
        & np.isfinite(ndvi)
        & np.isfinite(ndbi)
    )

    df = pd.DataFrame({
        "Temperature": lst[valid],
        "NDVI": ndvi[valid],
        "NDBI": ndbi[valid]
    })

    if len(df) < 2:
        st.warning("Insufficient valid data.")
        st.stop()

    ndvi_corr = df["Temperature"].corr(df["NDVI"])
    ndbi_corr = df["Temperature"].corr(df["NDBI"])

    c1, c2, c3 = st.columns(3)

    c1.metric("Temperature vs NDVI", f"{ndvi_corr:.3f}")
    c2.metric("Temperature vs NDBI", f"{ndbi_corr:.3f}")
    c3.metric("Valid Pixels Analysed", f"{len(df):,}")

    st.subheader("Surface Temperature Distribution")

    counts, edges = np.histogram(
        df["Temperature"], bins=40
    )

    fig = px.bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts,
        labels={"x": "Temperature (°C)", "y": "Pixel Count"},
        color_discrete_sequence=["#f97316"]
    )

    st.plotly_chart(fig, use_container_width=True)

    sample = df.sample(
        n=min(8000, len(df)),
        random_state=42
    )

    st.subheader("Vegetation vs Surface Temperature")

    fig = px.scatter(
        sample,
        x="NDVI",
        y="Temperature",
        opacity=0.45,
        color_discrete_sequence=["#22c55e"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Built-up Index vs Surface Temperature")

    fig = px.scatter(
        sample,
        x="NDBI",
        y="Temperature",
        opacity=0.45,
        color_discrete_sequence=["#ef4444"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Matrix")

    fig = px.imshow(
        df.corr(),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Pearson correlations use all jointly valid pixels. "
        "Scatter plots use a sample of up to 8,000 pixels. "
        "Correlation does not establish causation."
    )
