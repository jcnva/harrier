import re
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Harrier", layout="wide", page_icon='harrier.png',
    menu_items={'about': '**v1.0.3**\n\nhttps://github.com/jcnva/harrier\n\nCopyright © 2026 Jonathan Casanova'}
)
st.logo(image='harrier.png', size='large')
st.title("eBird Observations by Radius")

# --- DD Coordinate Pair Extraction from Observation Details ---
DD_PAIR_PATTERN = re.compile(
    r"(?<![\w.-])(?P<lat>[+-]?\d{1,2}\.\d+)\s*,\s*(?P<lon>[+-]?\d{1,3}\.\d+)(?![\w.-])"
)

def strip_subspecies_common_name(name: str) -> str:
    """Remove trailing (...) or [...] subspecies/group qualifiers from a common name."""
    cleaned = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]\s*$", "", str(name).strip())
    return cleaned.strip()


def extract_coords_from_details(text: object) -> list[tuple[float, float]]:
    """Extract (lat, lon) decimal pairs like `32.9317, -117.2435` from text."""
    if not isinstance(text, str) or not text.strip():
        return []

    coords: list[tuple[float, float]] = []
    for m in DD_PAIR_PATTERN.finditer(text):
        lat = float(m.group("lat"))
        lon = float(m.group("lon"))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            coords.append((lat, lon))

    return coords


def extract_priority_detail_coords(row: pd.Series) -> list[tuple[float, float]]:
    for col in ("Observation Details", "Checklist Comments"):
        if col in row.index:
            coords = extract_coords_from_details(row[col])
            if coords:
                return coords
    return []


@st.cache_data
def load_ebird_zip(uploaded_file) -> pd.DataFrame:
    """Extract MyEBirdData.csv from the uploaded zip and clean key columns."""
    with zipfile.ZipFile(uploaded_file) as zf:
        csv_files = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_files:
            raise ValueError("No CSV file found inside the uploaded ZIP archive.")
        # Prioritize MyEBirdData.csv if present, otherwise take the first CSV
        target_csv = next(
            (f for f in csv_files if f.endswith("MyEBirdData.csv")), csv_files[0]
        )
        with zf.open(target_csv) as f:
            df = pd.read_csv(f)

    # Standard eBird export column names
    required_cols = {"Common Name", "Scientific Name", "Latitude", "Longitude"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected eBird columns: {', '.join(missing)}")

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["Latitude", "Longitude", "Common Name"])

    # Exclude non-species entries (spuhs, slashes, hybrids) if desired, or keep all:
    # Uncomment the line below to filter strictly to true species:
    df = df[~df["Common Name"].str.contains(r"sp\.|/| x ", regex=True, na=False)]

    # Lump subspecies:
    df["Common Name"] = df["Common Name"].map(strip_subspecies_common_name)

    # Parse any DD coordinates in Observation Details
    details_col = "Observation Details"
    df["_detail_coords"] = df.apply(extract_priority_detail_coords, axis=1)

    return df


def haversine_miles(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized Haversine distance in statute miles."""
    earth_radius_miles = 3958.7613
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    return earth_radius_miles * c

def min_distance_including_details(
    sel_lat: float, sel_lon: float, df: pd.DataFrame
) -> np.ndarray:
    """Return the minimum distance (miles) from primary coords or any parsed detail coords."""
    primary_dist = haversine_miles(
        sel_lat, sel_lon, df["Latitude"].to_numpy(), df["Longitude"].to_numpy()
    )

    detail_lists = df["_detail_coords"].tolist()
    has_details = any(len(c) > 0 for c in detail_lists)
    if not has_details:
        return primary_dist

    flat_lats = []
    flat_lons = []
    row_indices = []
    for idx, coord_list in enumerate(detail_lists):
        for d_lat, d_lon in coord_list:
            flat_lats.append(d_lat)
            flat_lons.append(d_lon)
            row_indices.append(idx)

    detail_dists = haversine_miles(
        sel_lat, sel_lon, np.array(flat_lats, dtype=float), np.array(flat_lons, dtype=float)
    )

    best_detail = np.full(len(df), np.inf, dtype=float)
    np.minimum.at(best_detail, np.array(row_indices, dtype=int), detail_dists)

    return np.minimum(primary_dist, best_detail)


# --- Sidebar Controls ---
with st.sidebar:
    st.title("Harrier")
    uploaded_zip = st.file_uploader(
        "Upload eBird ZIP export (containing MyEBirdData.csv)", type=["zip"],
        help="""
        1. Log in to eBird
        2. Visit https://ebird.org/downloadMyData
        3. Click 'Request my Observations'
        4. Check your inbox for an email from ebird with download link
        5. Upload the file here
        """
    )

    radius_miles = st.slider(
        "Search Radius (miles)", min_value=0.5, max_value=50.0, value=5.0, step=0.5
    )
    show_all_points = st.checkbox("Show all checklist locations on map", value=True)

if not uploaded_zip:
    st.info("Upload your eBird `.zip` file in the sidebar to begin.")
    st.stop()

try:
    df = load_ebird_zip(uploaded_zip)
except Exception as e:
    st.error(f"Error reading file: {e}")
    st.stop()

# Initialize session state for the clicked map coordinates
if "selected_point" not in st.session_state:
    st.session_state.selected_point = (
        float(df["Latitude"].median()),
        float(df["Longitude"].median()),
    )

col_map, col_results = st.columns([3, 2])

with col_map:
    st.subheader("Click anywhere on the map to set search center")
    center_lat, center_lon = st.session_state.selected_point

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10)

    # Optional: Plot unique observation locations for visual reference
    if show_all_points:
        unique_locs = df[["Latitude", "Longitude", "Location"]].drop_duplicates()
        # Cap rendered markers to keep browser performance smooth on huge datasets
        for _, row in unique_locs.head(1500).iterrows():
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=3,
                color="#555555",
                fill=True,
                fill_opacity=0.5,
                tooltip=str(row.get("Location", "")),
            ).add_to(m)

    # Draw selected point and search radius circle
    folium.Marker(
        location=[center_lat, center_lon],
        tooltip=f"Selected Center ({center_lat:.4f}, {center_lon:.4f})",
        icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
    ).add_to(m)

    folium.Circle(
        location=[center_lat, center_lon],
        radius=radius_miles * 1609.344,  # Convert miles to meters
        color="#1f77b4",
        fill=True,
        fill_color="#1f77b4",
        fill_opacity=0.15,
        interactive=False
    ).add_to(m)

    map_data = st_folium(m, height=550, width="100%", key="ebird_map")

    # Update center point if the user clicked on the map
    if map_data and map_data.get("last_clicked"):
        clicked_lat = map_data["last_clicked"]["lat"]
        clicked_lon = map_data["last_clicked"]["lng"]
        if (clicked_lat, clicked_lon) != st.session_state.selected_point:
            st.session_state.selected_point = (clicked_lat, clicked_lon)
            st.rerun()

# --- Filter & Aggregate Species within Radius ---
sel_lat, sel_lon = st.session_state.selected_point
distances = min_distance_including_details(sel_lat, sel_lon, df)
nearby_df = df[distances <= radius_miles].copy()
nearby_df["Distance (mi)"] = distances[distances <= radius_miles]

with col_results:
    st.subheader("Observed Species")
    st.caption(
        f"Center: `{sel_lat:.4f}, {sel_lon:.4f}` | Radius: **{radius_miles} mi**"
    )

    if nearby_df.empty:
        st.warning("No observations found within this radius. Try clicking closer to a hotspot or increasing the radius.")
    else:
        # Aggregate per species
        agg_dict = {
            "Scientific Name": ("Scientific Name", "first"),
            "Checklists": ("Submission ID", "nunique"),
            "Closest (mi)": ("Distance (mi)", lambda s: round(s.min(), 2)),
        }

        agg_dict["First seen"] = ("Date", "min")

        species_summary = (
            nearby_df.groupby("Common Name", as_index=False)
            .agg(**agg_dict)
            .sort_values(by=["First seen", "Common Name"], ascending=[False, True])
        )

        # Metric cards
        m1, m2 = st.columns(2)
        m1.metric("Unique Species", len(species_summary))
        m2.metric("Total Sightings", len(nearby_df))

        st.dataframe(
            species_summary,
            width='stretch',
            hide_index=True,
            height=420,
        )
