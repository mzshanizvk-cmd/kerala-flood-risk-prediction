import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import folium
import geopandas as gpd
import pandas as pd
import requests
import streamlit as st
from folium.plugins import FastMarkerCluster
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation

# ---------------------------------------------------------
# PAGE AND PATHS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Kerala Flood Risk Monitoring System",
    page_icon="🌧️",
    layout="wide",
)

st.title("Kerala Flood Risk Prediction & Evacuation Planning")
# CURRENT USER LOCATION
st.subheader("📍 Your Current Location")

location = streamlit_geolocation()

if isinstance(location, dict) and location.get("latitude") is not None:
    user_lat = float(location["latitude"])
    user_lon = float(location["longitude"])

    st.success("Current location detected!")
    st.write(f"Latitude: {user_lat:.6f}")
    st.write(f"Longitude: {user_lon:.6f}")

    st.session_state["user_lat"] = user_lat
    st.session_state["user_lon"] = user_lon
else:
    st.info("Click the location button and allow browser location access.")
st.caption("Integrated GIS dashboard | Kerala, India")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = BASE_DIR

DISTRICTS = {
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Kollam": (8.8932, 76.6141),
    "Pathanamthitta": (9.2648, 76.7870),
    "Alappuzha": (9.4981, 76.3388),
    "Kottayam": (9.5916, 76.5222),
    "Idukki": (9.8494, 76.9720),
    "Ernakulam": (9.9816, 76.2999),
    "Thrissur": (10.5276, 76.2144),
    "Palakkad": (10.7867, 76.6548),
    "Malappuram": (11.0510, 76.0711),
    "Kozhikode": (11.2588, 75.7804),
    "Wayanad": (11.6854, 76.1320),
    "Kannur": (11.8745, 75.3704),
    "Kasaragod": (12.4996, 74.9869),
}

# ---------------------------------------------------------
# CACHED DATA LOADERS
# ---------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def get_forecast():
    """Fetch the 14 district forecasts concurrently."""
    url = "https://api.open-meteo.com/v1/forecast"

    def fetch_one(item):
        district, (lat, lon) = item
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "precipitation_sum,precipitation_probability_max",
            "forecast_days": 5,
            "timezone": "Asia/Kolkata",
        }
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        daily = response.json()["daily"]

        return [
            {
                "District": district,
                "Date": date,
                "Rainfall_mm": daily["precipitation_sum"][i],
                "Rain_Probability_Percent":
                    daily["precipitation_probability_max"][i],
            }
            for i, date in enumerate(daily["time"])
        ]

    records = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        futures = [
            pool.submit(fetch_one, item)
            for item in DISTRICTS.items()
        ]
        for future in as_completed(futures):
            records.extend(future.result())

    return pd.DataFrame(records)


@st.cache_data(show_spinner=False)
def load_geojson(path, target_crs="EPSG:4326", simplify_m=None):
    """Read, reproject and optionally simplify a GIS file once."""
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"Missing coordinate reference system: {path}")
    if simplify_m is not None:
        gdf = gdf.to_crs("EPSG:32643")
        gdf["geometry"] = gdf.geometry.simplify(
            simplify_m, preserve_topology=True
        )
    gdf = gdf.to_crs(target_crs)
    return gdf.to_json()


@st.cache_data(show_spinner=False)
def load_school_points(path):
    schools = pd.read_csv(path, usecols=[
        "school_name", "district", "latitude", "longitude"
    ])
    schools["latitude"] = pd.to_numeric(
        schools["latitude"], errors="coerce"
    )
    schools["longitude"] = pd.to_numeric(
        schools["longitude"], errors="coerce"
    )
    schools = schools.dropna(subset=["latitude", "longitude"])
    schools = schools[
        schools["latitude"].between(7.0, 14.0)
        & schools["longitude"].between(74.0, 79.0)
    ]
    return schools


@st.cache_data(show_spinner=False)
def load_blockage_reports(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def rainfall_colour(mm):
    if pd.isna(mm):
        return "#808080"
    if mm >= 64.5:
        return "#d7191c"
    if mm >= 15.5:
        return "#fdae61"
    if mm >= 2.5:
        return "#ffffbf"
    return "#1a9641"


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.header("Map Layer Controls")
show_rainfall = st.sidebar.checkbox("Rainfall forecast", value=True)
show_districts = st.sidebar.checkbox("District boundaries", value=True)
show_rivers = st.sidebar.checkbox("River network", value=True)
show_roads = st.sidebar.checkbox("Kerala Road Network", value=False)
show_schools = st.sidebar.checkbox("School candidate locations", value=True)
show_susceptibility = st.sidebar.checkbox(
    "Preliminary flood susceptibility", value=True
)
show_reports = st.sidebar.checkbox("Reported road blockages", value=True)

if st.sidebar.button("Refresh rainfall forecast"):
    get_forecast.clear()

# ---------------------------------------------------------
# RAINFALL
# ---------------------------------------------------------
try:
    forecast = get_forecast()
    st.success("Five-day rainfall forecast loaded for Kerala.")
except Exception as exc:
    st.warning(f"Rainfall forecast temporarily unavailable: {exc}")
    forecast = pd.DataFrame(columns=[
        "District", "Date", "Rainfall_mm", "Rain_Probability_Percent"
    ])

# ---------------------------------------------------------
# BUILD MAP
# ---------------------------------------------------------
# CURRENT LOCATION
location = streamlit_geolocation(key="current_location")

user_lat = None
user_lon = None

if isinstance(location, dict) and location.get("latitude") is not None:
    user_lat = float(location["latitude"])
    user_lon = float(location["longitude"])
map_view = folium.Map(
    location=[10.5, 76.2],
    zoom_start=7,
    tiles="OpenStreetMap",
    prefer_canvas=True,
    control_scale=True,
)
# SHOW CURRENT LOCATION ON MAP
if user_lat is not None and user_lon is not None:
    folium.Marker(
        location=[user_lat, user_lon],
        tooltip="Your Current Location",
        popup="You are here",
        icon=folium.Icon(color="blue", icon="user")
    ).add_to(map_view)
# Susceptibility image overlay
susceptibility_file = os.path.join(
    DATA, "Kerala_Susceptibility_Overlay.png"
)
if show_susceptibility and os.path.exists(susceptibility_file):
    folium.raster_layers.ImageOverlay(
        image=susceptibility_file,
        bounds=[
            [7.979711988, 74.668037592],
            [13.549711988, 78.293037592],
        ],
        opacity=0.50,
        name="Preliminary Flood Susceptibility",
        interactive=False,
        cross_origin=False,
        zindex=2,
    ).add_to(map_view)

# District boundaries and rainfall choropleth-style fill
district_file = os.path.join(DATA, "Kerala_Districts_Polygon.gpkg")
if os.path.exists(district_file) and (show_districts or show_rainfall):
    try:
        district_json = load_geojson(district_file)
        districts = gpd.read_file(district_file)
        if districts.crs is None:
            raise ValueError("District file has no CRS.")
        districts = districts.to_crs("EPSG:4326")

        if not forecast.empty:
            rain_summary = forecast.groupby("District").agg(
                Maximum_Rainfall_mm=("Rainfall_mm", "max"),
                Five_Day_Total_mm=("Rainfall_mm", "sum"),
                Rain_Probability=("Rain_Probability_Percent", "max"),
            ).reset_index()
            districts = districts.merge(
                rain_summary,
                left_on="shapeName",
                right_on="District",
                how="left",
            )
        else:
            districts["Maximum_Rainfall_mm"] = None
            districts["Five_Day_Total_mm"] = None
            districts["Rain_Probability"] = None

        if show_rainfall:
            # Rebuild GeoJSON with the forecast properties for tooltips.
            district_json = districts.to_json()
            layer_name = "Rainfall Forecast by District"
        else:
            layer_name = "District Boundaries"

        def district_style(feature):
            props = feature["properties"]
            fill = (
                rainfall_colour(props.get("Maximum_Rainfall_mm"))
                if show_rainfall else "#ffffff"
            )
            return {
                "fillColor": fill,
                "color": "#333333",
                "weight": 1.2,
                "fillOpacity": 0.48 if show_rainfall else 0.04,
            }

        tooltip_fields = ["shapeName"]
        tooltip_aliases = ["District:"]
        if show_rainfall:
            tooltip_fields += [
                "Maximum_Rainfall_mm",
                "Five_Day_Total_mm",
                "Rain_Probability",
            ]
            tooltip_aliases += [
                "Maximum forecast rainfall (mm):",
                "Five-day total rainfall (mm):",
                "Rain probability (%):",
            ]

        folium.GeoJson(
            district_json,
            name=layer_name,
            style_function=district_style,
            tooltip=folium.GeoJsonTooltip(
                fields=tooltip_fields,
                aliases=tooltip_aliases,
                localize=True,
            ),
        ).add_to(map_view)
    except Exception as exc:
        st.warning(f"District layer could not be loaded: {exc}")
else:
    if not os.path.exists(district_file):
        st.warning("District boundary file not found.")

# River network
river_file = os.path.join(DATA, "Kerala_Rivers_Clipped.gpkg")
if show_rivers and os.path.exists(river_file):
    try:
        river_json = load_geojson(river_file)
        folium.GeoJson(
            river_json,
            name="Kerala River Network",
            style_function=lambda feature: {
                "color": "#168BDB", "weight": 1.5, "opacity": 0.8
            },
        ).add_to(map_view)
    except Exception as exc:
        st.warning(f"River layer could not be loaded: {exc}")

# Roads: simplified and cached before serialization
road_file = os.path.join(DATA, "Kerala_Roads_Light.gpkg")
if show_roads and os.path.exists(road_file):
    try:
        road_json = load_geojson(road_file, simplify_m=100)
        folium.GeoJson(
            road_json,
            name="Kerala Road Network",
            style_function=lambda feature: {
                "color": "#ff8c00", "weight": 1, "opacity": 0.65
            },
        ).add_to(map_view)
    except Exception as exc:
        st.warning(f"Road layer could not be loaded: {exc}")

# School candidates: fast browser-side cluster, loaded from cached CSV
school_file = os.path.join(DATA, "kite_school_candidates.csv")
if show_schools and os.path.exists(school_file):
    try:
        schools = load_school_points(school_file)
        locations = schools[["latitude", "longitude"]].values.tolist()

        school_group = folium.FeatureGroup(
            name="School Candidates (mapped locations; not verified shelters)",
            show=True,
        )
        FastMarkerCluster(
            data=locations,
            callback="""
            function (row) {
                return L.circleMarker(
                    new L.LatLng(row[0], row[1]),
                    {
                        radius: 4,
                        color: 'red',
                        fillColor: 'red',
                        fillOpacity: 0.8,
                        weight: 1
                    }
                );
            }
            """,
        ).add_to(school_group)
        school_group.add_to(map_view)
    except Exception as exc:
        st.warning(f"School layer could not be loaded: {exc}")

# Reported road blockages - one layer only (duplicate removed)
report_file = os.path.join(DATA, "blocked_road_reports.csv")
if show_reports and os.path.exists(report_file):
    try:
        reports = load_blockage_reports(report_file)
        if not reports.empty:
            required = {"latitude", "longitude", "reason", "description"}
            if required.issubset(reports.columns):
                report_group = folium.FeatureGroup(
                    name="Reported Road Blockages (unverified)",
                    show=True,
                )
                for _, report in reports.iterrows():
                    if pd.isna(report["latitude"]) or pd.isna(report["longitude"]):
                        continue
                    folium.Marker(
                        location=[
                            float(report["latitude"]),
                            float(report["longitude"]),
                        ],
                        popup=(
                            f"Reason: {report['reason']}<br>"
                            f"Details: {report['description']}<br>"
                            "Status: Unverified"
                        ),
                        tooltip="Unverified road blockage report",
                        icon=folium.Icon(color="red", icon="warning-sign"),
                    ).add_to(report_group)
                report_group.add_to(map_view)
    except Exception as exc:
        st.warning(f"Blockage reports could not be loaded: {exc}")

# Route layer
if "route_points" not in st.session_state:
    st.session_state.route_points = None

if st.session_state.route_points:
    folium.PolyLine(
        st.session_state.route_points,
        color="purple",
        weight=6,
        opacity=0.9,
        tooltip="Suggested driving route (not verified flood-safe)",
    ).add_to(map_view)
    if "route_start" in st.session_state:
        folium.Marker(
            st.session_state.route_start,
            tooltip="Starting point",
            icon=folium.Icon(color="green"),
        ).add_to(map_view)
    if "route_end" in st.session_state:
        folium.Marker(
            st.session_state.route_end,
            tooltip="Destination",
            icon=folium.Icon(color="red"),
        ).add_to(map_view)
    map_view.fit_bounds(st.session_state.route_points)

folium.LayerControl(collapsed=True).add_to(map_view)

# ---------------------------------------------------------
# DISPLAY MAP
# ---------------------------------------------------------
st.subheader("Integrated Kerala GIS Map")
st_folium(
    map_view,
    width=None,
    height=650,
    key="integrated_kerala_map",
    returned_objects=[],
)

# ---------------------------------------------------------
# ROUTE PLANNER
# ---------------------------------------------------------
st.subheader("Evacuation Route Planner")
st.warning(
    "Prototype driving route only. It does not automatically avoid "
    "flooded roads and is not a verified flood-safe route."
)

with st.form("route_planner_form"):
    st.write("Enter starting and destination coordinates.")
    c1, c2 = st.columns(2)
    with c1:
        start_lat = st.number_input(
            "Starting latitude", value=11.2588, format="%.6f"
        )
        start_lon = st.number_input(
            "Starting longitude", value=75.7804, format="%.6f"
        )
    with c2:
        end_lat = st.number_input(
            "Destination latitude", value=11.3000, format="%.6f"
        )
        end_lon = st.number_input(
            "Destination longitude", value=75.8500, format="%.6f"
        )
    find_route = st.form_submit_button("Find Driving Route")

if find_route:
    try:
        route_url = (
            "https://router.project-osrm.org/route/v1/driving/"
            f"{start_lon},{start_lat};{end_lon},{end_lat}"
            "?overview=full&geometries=geojson"
        )
        response = requests.get(route_url, timeout=12)
        response.raise_for_status()
        route_data = response.json()

        if route_data.get("code") == "Ok" and route_data.get("routes"):
            route = route_data["routes"][0]
            st.session_state.route_points = [
                [lat, lon]
                for lon, lat in route["geometry"]["coordinates"]
            ]
            st.session_state.route_start = [start_lat, start_lon]
            st.session_state.route_end = [end_lat, end_lon]
            st.success(
                f"Route calculated: {route['distance'] / 1000:.2f} km, "
                f"estimated {route['duration'] / 60:.1f} minutes."
            )
            st.info("Refresh the map display to show the newly calculated route.")
        else:
            st.session_state.route_points = None
            st.error("No driving route found.")
    except Exception as exc:
        st.error(f"Route request failed: {exc}")

# ---------------------------------------------------------
# ROAD BLOCKAGE REPORT FORM
# ---------------------------------------------------------
st.markdown("---")
st.header("Report a Blocked Road")
st.write("Reports are user-submitted and remain unverified.")

with st.form("blocked_road_form"):
    c1, c2 = st.columns(2)
    with c1:
        latitude = st.number_input(
            "Latitude", min_value=7.0, max_value=14.0,
            value=11.2588, format="%.6f"
        )
    with c2:
        longitude = st.number_input(
            "Longitude", min_value=74.0, max_value=78.5,
            value=75.7804, format="%.6f"
        )
    reason = st.selectbox(
        "Reason for blockage",
        ["Flooding", "Landslide", "Road damage", "Fallen tree", "Other"],
    )
    description = st.text_area("Additional details")
    submitted = st.form_submit_button("Submit Road Report")

if submitted:
    new_report = pd.DataFrame([{
        "latitude": latitude,
        "longitude": longitude,
        "reason": reason,
        "description": description,
        "reported_at": pd.Timestamp.now().isoformat(),
        "status": "Unverified",
    }])
    header_needed = (
        not os.path.exists(report_file) or os.path.getsize(report_file) == 0
    )
    new_report.to_csv(
        report_file, mode="a", header=header_needed, index=False
    )
    load_blockage_reports.clear()
    st.success("Road report submitted. Status: Unverified.")

# ---------------------------------------------------------
# SCHOOL STATISTICS
# ---------------------------------------------------------
st.markdown("---")
st.header("🏫 Kerala School Candidate Statistics")

if os.path.exists(school_file):
    try:
        school_stats = load_school_points(school_file)
        counts = (
            school_stats.groupby("district")
            .size()
            .reset_index(name="School Candidates")
            .sort_values("School Candidates", ascending=False)
        )
        if not counts.empty:
            total = len(school_stats)
            high = counts.iloc[0]
            low = counts.iloc[-1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Total mapped candidates", f"{total:,}")
            c2.metric("Highest count", str(high["district"]))
            c3.metric("Lowest count", str(low["district"]))
            st.bar_chart(counts.set_index("district"))
            st.dataframe(counts, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.warning(f"School statistics unavailable: {exc}")

# ---------------------------------------------------------
# RAINFALL TABLES
# ---------------------------------------------------------
st.markdown("---")
st.header("Five-Day District Rainfall Forecast")

if not forecast.empty:
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    summary = forecast.groupby("District").agg(
        Maximum_Rainfall_mm=("Rainfall_mm", "max"),
        Total_Rainfall_mm=("Rainfall_mm", "sum"),
        Maximum_Probability=("Rain_Probability_Percent", "max"),
    ).reset_index()
    st.subheader("District Rainfall Summary")
    st.dataframe(
        summary.round(1), use_container_width=True, hide_index=True
    )

st.markdown("---")
st.warning(
    "Research prototype only. Rainfall forecasts are not official IMD "
    "warnings. School locations are mapped candidates, not verified "
    "emergency shelters. Flood susceptibility and evacuation routes are "
    "not validated for real emergency use."
)
