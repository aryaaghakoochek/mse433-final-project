import html
import json
import os
from datetime import datetime
from typing import Any, Dict, List
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
NEO4J_BROWSER_URL = os.getenv("NEO4J_BROWSER_URL", "https://browser.neo4j.io")
NEW_YORK_TZ = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="Bike Share Rebalancing Copilot",
    page_icon="🚲",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero {
        padding: 1.5rem 1.75rem;
        border-radius: 24px;
        background: linear-gradient(135deg, #0f3d3e 0%, #135b5f 55%, #3da76f 100%);
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 16px 40px rgba(15, 61, 62, 0.18);
    }
    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
    }
    .hero p {
        margin: 0.55rem 0 0 0;
        max-width: 60rem;
        line-height: 1.5;
    }
    .chip-row {
        margin-top: 1rem;
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .chip {
        display: inline-block;
        border-radius: 999px;
        padding: 0.35rem 0.75rem;
        background: rgba(255,255,255,0.14);
        font-size: 0.88rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 3.25rem;
        padding: 0 1.15rem;
        background: #ffffff;
        border-radius: 16px 16px 0 0;
        transition: all 0.18s ease;
    }
    .stTabs [data-baseweb="tab"] p {
        font-size: 1.12rem;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #f5f8f8;
    }
    .stTabs [aria-selected="true"] {
        box-shadow: inset 0 -3px 0 #ef4444;
    }
    .decision-box {
        padding: 1.4rem 1.6rem;
        border-radius: 22px;
        background: linear-gradient(135deg, #113e3f 0%, #17615d 100%);
        color: white;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .decision-box h2, .decision-box h3, .decision-box p {
        color: white;
        margin: 0.15rem 0;
    }
    .context-card {
        border: 1px solid rgba(15, 61, 62, 0.10);
        border-radius: 18px;
        padding: 1rem;
        background: #fbfcfc;
    }
    .soft-label {
        color: #6b7280;
        font-size: 0.9rem;
        margin-bottom: 0.25rem;
    }
    .detail-card {
        border: 1px solid rgba(15, 61, 62, 0.12);
        border-radius: 18px;
        padding: 1rem 1rem 0.9rem 1rem;
        background: #ffffff;
        min-height: 132px;
        margin-bottom: 0.75rem;
    }
    .detail-label {
        color: #556070;
        font-size: 0.95rem;
        margin-bottom: 0.55rem;
        line-height: 1.25;
    }
    .detail-value {
        color: #273043;
        font-size: 1.35rem;
        font-weight: 600;
        line-height: 1.15;
        word-break: break-word;
        overflow-wrap: anywhere;
    }
    .forecast-card {
        border: 1px solid rgba(15, 61, 62, 0.12);
        border-radius: 18px;
        padding: 1rem 1rem 0.9rem 1rem;
        background: #ffffff;
        min-height: 230px;
        margin-bottom: 0.75rem;
    }
    .forecast-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.8rem;
    }
    .forecast-card.source {
        box-shadow: inset 4px 0 0 #2aa465;
    }
    .forecast-card.target {
        box-shadow: inset 4px 0 0 #dc4e41;
    }
    .forecast-role {
        color: #6b7280;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }
    .forecast-station {
        color: #273043;
        font-size: 1.1rem;
        font-weight: 600;
        line-height: 1.25;
        margin-bottom: 0.9rem;
        word-break: break-word;
        overflow-wrap: anywhere;
    }
    .forecast-main {
        display: flex;
        align-items: baseline;
        gap: 0.55rem;
        margin-bottom: 0.7rem;
        flex-wrap: wrap;
    }
    .forecast-main .big {
        color: #273043;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1;
    }
    .forecast-main .arrow {
        color: #6b7280;
        font-size: 1.2rem;
        font-weight: 600;
    }
    .forecast-main .label {
        color: #6b7280;
        font-size: 0.9rem;
    }
    .forecast-chip {
        display: inline-block;
        border-radius: 999px;
        padding: 0.28rem 0.65rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.85rem;
    }
    .forecast-chip.draining {
        background: rgba(220, 78, 65, 0.12);
        color: #b2362b;
    }
    .forecast-chip.filling {
        background: rgba(42, 164, 101, 0.12);
        color: #197446;
    }
    .forecast-stats {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.7rem 0.9rem;
    }
    .forecast-stat {
        border-top: 1px solid rgba(15, 61, 62, 0.08);
        padding-top: 0.55rem;
    }
    .forecast-stat-label {
        color: #6b7280;
        font-size: 0.82rem;
        margin-bottom: 0.18rem;
    }
    .forecast-stat-value {
        color: #273043;
        font-size: 1rem;
        font-weight: 600;
    }
    .flow-diagram {
        display: flex;
        flex-direction: column;
        gap: 0.65rem;
        margin: 0.75rem 0 1rem 0;
    }
    .flow-step {
        display: grid;
        grid-template-columns: 42px 1fr;
        gap: 0.85rem;
        align-items: start;
        border: 1px solid rgba(15, 61, 62, 0.12);
        border-radius: 18px;
        background: #ffffff;
        padding: 0.9rem 1rem;
    }
    .flow-number {
        width: 42px;
        height: 42px;
        border-radius: 999px;
        background: linear-gradient(135deg, #135b5f 0%, #3da76f 100%);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        font-weight: 700;
    }
    .flow-title {
        color: #273043;
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .flow-body {
        color: #556070;
        font-size: 0.95rem;
        line-height: 1.45;
    }
    .flow-arrow {
        color: #94A3B8;
        font-size: 1.25rem;
        text-align: center;
        line-height: 1;
    }
    .field-help-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0.25rem 0 0.45rem 0;
    }
    .field-help-title {
        color: #273043;
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.25;
    }
    .field-help {
        position: relative;
        display: inline-block;
    }
    .field-help summary {
        list-style: none;
        width: 1.65rem;
        height: 1.65rem;
        border-radius: 999px;
        border: 1px solid rgba(15, 61, 62, 0.18);
        background: #f8fafc;
        color: #135b5f;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        font-weight: 700;
        cursor: pointer;
        user-select: none;
    }
    .field-help summary::-webkit-details-marker {
        display: none;
    }
    .field-help[open] summary {
        background: #135b5f;
        color: #ffffff;
    }
    .field-help-body {
        position: absolute;
        right: 0;
        bottom: calc(100% + 0.55rem);
        width: min(24rem, 80vw);
        padding: 0.8rem 0.9rem;
        border-radius: 16px;
        border: 1px solid rgba(15, 61, 62, 0.12);
        background: #ffffff;
        color: #556070;
        font-size: 0.92rem;
        line-height: 1.45;
        box-shadow: 0 18px 32px rgba(15, 61, 62, 0.12);
        z-index: 999;
    }
    @media (max-width: 980px) {
        .forecast-grid {
            grid-template-columns: 1fr;
        }
        .stTabs [data-baseweb="tab"] {
            min-width: 0;
            padding: 0 0.8rem;
        }
        .stTabs [data-baseweb="tab"] p {
            font-size: 1rem;
        }
        .field-help-body {
            width: min(18rem, 84vw);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_decision_label(value: Any) -> str:
    if not value:
        return "Pending"
    return str(value).replace("_", " ").title()


def _parse_timestamp_to_new_york(value: Any) -> datetime:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=NEW_YORK_TZ)
    return dt.astimezone(NEW_YORK_TZ)


def format_new_york_time(value: Any, fallback: str = "Unknown") -> str:
    dt = _parse_timestamp_to_new_york(value)
    if not dt:
        return fallback
    date_part = dt.strftime("%a, %b %d").replace(" 0", " ")
    time_part = dt.strftime("%I:%M %p").lstrip("0")
    return f"{date_part}, {time_part} ET"


def current_new_york_time_label() -> str:
    return format_new_york_time(datetime.now(tz=NEW_YORK_TZ))


def forecast_window_label(time_context: Dict[str, Any]) -> str:
    minutes = int((time_context or {}).get("forecast_horizon_minutes") or 90)
    return "{minutes}-minute".format(minutes=minutes)


def render_inline_help_label(title: str, help_text: str):
    st.markdown(
        """
        <div class="field-help-row">
            <div class="field-help-title">{title}</div>
            <details class="field-help">
                <summary title="What is this field for?">?</summary>
                <div class="field-help-body">{help_text}</div>
            </details>
        </div>
        """.format(
            title=html.escape(title),
            help_text=html.escape(help_text),
        ),
        unsafe_allow_html=True,
    )


def prettify_number(value: Any, suffix: str = "") -> str:
    if value is None or value == "":
        return "N/A"
    try:
        if isinstance(value, int):
            return f"{value}{suffix}"
        return f"{float(value):.2f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def load_live_overview() -> Dict[str, Any]:
    try:
        response = requests.get(f"{API_BASE_URL}/live-overview", timeout=40)
        response.raise_for_status()
        return response.json()
    except Exception:
        from services.orchestration import get_live_overview

        return {"status": "ok", **get_live_overview()}


def load_recommended_moves(limit: int = 10) -> Dict[str, Any]:
    try:
        response = requests.get(f"{API_BASE_URL}/recommended-moves", params={"limit": limit}, timeout=90)
        response.raise_for_status()
        return response.json()
    except Exception:
        from services.orchestration import get_recommended_moves_feed

        return {"status": "ok", **get_recommended_moves_feed(limit=limit)}


def load_recent_decisions(limit: int = 20) -> List[Dict[str, Any]]:
    from services.graph import get_recent_decisions

    return get_recent_decisions(limit=limit)


def _selected_rows_from_event(event: Any) -> List[int]:
    try:
        return list(event.selection.rows)
    except Exception:
        return []


def _selected_rows_from_state(table_key: str) -> List[int]:
    state = st.session_state.get(table_key)
    if not state:
        return []
    try:
        if isinstance(state, dict):
            selection = state.get("selection", {})
            rows = selection.get("rows", [])
            return list(rows or [])
        selection = getattr(state, "selection", None)
        if selection is not None:
            rows = getattr(selection, "rows", [])
            return list(rows or [])
    except Exception:
        return []
    return []


def _build_station_display_rows(rows: List[Dict[str, Any]], metric_key: str) -> List[Dict[str, Any]]:
    display_rows = []
    for station in rows[:5]:
        display_rows.append(
            {
                "Station": station.get("name"),
                "Zone": station.get("zone"),
                "Bikes": station.get("num_bikes_available"),
                "Docks": station.get("num_docks_available"),
                "Capacity": station.get("capacity"),
                "Signal": station.get(metric_key),
            }
        )
    return display_rows


def get_selected_station_names(snapshot: Dict[str, Any]) -> List[str]:
    selected_names: List[str] = []
    table_specs = [
        ("at_risk_table", snapshot.get("top_shortage_stations", []), "bike_deficit"),
        ("surplus_table", snapshot.get("top_surplus_stations", []), "bike_surplus"),
    ]
    for table_key, rows, metric_key in table_specs:
        display_rows = _build_station_display_rows(rows, metric_key)
        selected_rows = _selected_rows_from_state(table_key)
        for idx in selected_rows:
            if 0 <= idx < len(display_rows):
                selected_names.append(display_rows[idx]["Station"])
    return list(dict.fromkeys(name for name in selected_names if name))


def render_station_table(title: str, rows: List[Dict[str, Any]], metric_key: str, table_key: str) -> List[str]:
    st.markdown(f"#### {title}")
    if not rows:
        st.info("No live rows available.")
        return []
    display_rows = _build_station_display_rows(rows, metric_key)
    event = st.dataframe(
        pd.DataFrame(display_rows),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=table_key,
    )
    selected_rows = _selected_rows_from_event(event)
    selected_names = [
        display_rows[idx]["Station"]
        for idx in selected_rows
        if 0 <= idx < len(display_rows)
    ]
    if selected_names:
        st.caption("Selected for map focus: " + ", ".join(selected_names))
    else:
        st.caption("Click one or more rows to isolate those stations on the map.")
    return selected_names


def render_detail_card(label: str, value: Any):
    st.markdown(
        """
        <div class="detail-card">
            <div class="detail-label">{label}</div>
            <div class="detail-value">{value}</div>
        </div>
        """.format(label=label, value=value if value not in (None, "") else "N/A"),
        unsafe_allow_html=True,
    )


def _station_pressure_type(station: Dict[str, Any]) -> str:
    bike_deficit = int(station.get("bike_deficit") or 0)
    bike_surplus = int(station.get("bike_surplus") or 0)
    dock_deficit = int(station.get("dock_deficit") or 0)

    if bike_deficit >= max(bike_surplus, dock_deficit) and bike_deficit > 0:
        return "Bike Shortage"
    if dock_deficit >= max(bike_deficit, bike_surplus) and dock_deficit > 0:
        return "Dock Pressure"
    if bike_surplus > 0:
        return "Bike Surplus"
    return "Balanced"


def _station_color(station: Dict[str, Any]) -> List[int]:
    pressure_type = _station_pressure_type(station)
    if pressure_type == "Bike Shortage":
        return [220, 78, 65, 190]
    if pressure_type == "Dock Pressure":
        return [242, 166, 43, 185]
    if pressure_type == "Bike Surplus":
        return [41, 163, 101, 175]
    return [66, 93, 125, 125]


def _find_station(snapshot: Dict[str, Any], station_name: str) -> Dict[str, Any]:
    if not station_name:
        return {}
    for station in snapshot.get("stations", []):
        if station.get("name") == station_name:
            return station
    return {}


def _find_station_by_id(snapshot: Dict[str, Any], station_id: str) -> Dict[str, Any]:
    if not station_id:
        return {}
    for station in snapshot.get("stations", []):
        if station.get("station_id") == station_id:
            return station
    return {}


def _fit_move_map_zoom(lats: List[float], lons: List[float]) -> float:
    if not lats or not lons:
        return 12.0
    lat_span = max(lats) - min(lats)
    lon_span = max(lons) - min(lons)
    span = max(lat_span, lon_span)
    if span >= 0.22:
        return 10.2
    if span >= 0.14:
        return 10.9
    if span >= 0.08:
        return 11.5
    if span >= 0.04:
        return 12.1
    if span >= 0.02:
        return 12.7
    return 13.2


def _google_maps_directions_url(source: Dict[str, Any], target: Dict[str, Any]) -> str:
    if not source or not target:
        return ""
    return (
        "https://www.google.com/maps/dir/?api=1&origin={origin}&destination={destination}&travelmode=driving"
    ).format(
        origin=quote("{lat},{lon}".format(lat=source["lat"], lon=source["lon"])),
        destination=quote("{lat},{lon}".format(lat=target["lat"], lon=target["lon"])),
    )


def build_trace_query(decision_id: str) -> str:
    return (
        "MATCH (d:Decision {id: '%s'})\n"
        "OPTIONAL MATCH p1=(a:Actor)-[:MADE]->(d)\n"
        "OPTIONAL MATCH p2=(d)-[:USES_SOURCE]->(src:Station)-[:IN_ZONE]->(srcZone:Zone)\n"
        "OPTIONAL MATCH p3=(d)-[:PROTECTS_TARGET]->(dst:Station)-[:IN_ZONE]->(dstZone:Zone)\n"
        "OPTIONAL MATCH p4=(d)-[:CONSIDERED]->(m:MoveOption)\n"
        "OPTIONAL MATCH p5=(m)-[:FROM]->(mSrc:Station)\n"
        "OPTIONAL MATCH p6=(m)-[:TO]->(mDst:Station)\n"
        "OPTIONAL MATCH p7=(d)-[:CONSIDERED_FORECAST]->(f:DemandForecast)-[:FOR_STATION]->(fs:Station)\n"
        "OPTIONAL MATCH p8=(d)-[:FOLLOWS]->(r:OperationalRule)\n"
        "OPTIONAL MATCH p9=(d)-[:AFFECTED_BY]->(w:WeatherSnapshot)\n"
        "OPTIONAL MATCH p10=(d)-[:CONSIDERED_TRAFFIC]->(t:TrafficSnapshot)\n"
        "OPTIONAL MATCH p11=(d)-[:CONSIDERED_AT]->(tc:TimeContext)\n"
        "OPTIONAL MATCH p12=(d)-[:USED_SNAPSHOT]->(snap:NetworkSnapshot)\n"
        "OPTIONAL MATCH p13=(d)-[:RECOMMENDS_PLAN]->(plan:MovePlan)\n"
        "OPTIONAL MATCH p14=(plan)-[:CONTAINS_STEP]->(step:PlanStep)\n"
        "OPTIONAL MATCH p15=(step)-[:FROM]->(stepSrc:Station)\n"
        "OPTIONAL MATCH p16=(step)-[:TO]->(stepDst:Station)\n"
        "OPTIONAL MATCH p17=(step)-[:DERIVED_FROM]->(planMove:MoveOption)\n"
        "OPTIONAL MATCH p18=(d)-[:BASED_ON_INTENT]->(intent:IntentProfile)\n"
        "OPTIONAL MATCH p19=(intent)-[:PRIORITIZES]->(priority:PriorityProfile)\n"
        "OPTIONAL MATCH p20=(intent)-[:CONSTRAINED_BY]->(constraint:ScenarioConstraint)\n"
        "OPTIONAL MATCH p21=(m)-[:IMPACTED_BY]->(trafficEvent:TrafficEvent)-[:REPORTED_IN]->(t)\n"
        "OPTIONAL MATCH p22=(d)-[:USED_OPTIMIZER]->(opt:OptimizationRun)\n"
        "OPTIONAL MATCH p23=(opt)-[:BOUND_BY]->(binding:BindingConstraint)\n"
        "OPTIONAL MATCH p24=(opt)-[:STOPPED_FOR]->(marginal:MarginalDecision)\n"
        "OPTIONAL MATCH p25=(m)-[:REJECTED_FOR]->(rejected:RejectedMoveReason)\n"
        "RETURN p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18, p19, p20, p21, p22, p23, p24, p25"
    ) % decision_id


def render_network_map(
    snapshot: Dict[str, Any],
    filter_key: str = "All",
    selected_station_names: List[str] = None,
):
    stations = snapshot.get("stations", [])
    if not stations:
        st.info("No station coordinates are available for the current snapshot.")
        return

    selected_set = set(selected_station_names or [])
    map_rows = []
    lat_total = 0.0
    lon_total = 0.0
    for station in stations:
        lat = station.get("lat")
        lon = station.get("lon")
        if lat is None or lon is None:
            continue
        pressure_type = _station_pressure_type(station)
        if selected_set and station.get("name") not in selected_set:
            continue
        if not selected_set and filter_key != "All" and pressure_type != filter_key:
            continue
        lat_total += float(lat)
        lon_total += float(lon)
        map_rows.append(
            {
                "name": station.get("name"),
                "zone": station.get("zone"),
                "pressure_type": pressure_type,
                "lat": float(lat),
                "lon": float(lon),
                "capacity": station.get("capacity"),
                "bikes": station.get("num_bikes_available"),
                "docks": station.get("num_docks_available"),
                "bike_deficit": station.get("bike_deficit"),
                "bike_surplus": station.get("bike_surplus"),
                "dock_deficit": station.get("dock_deficit"),
                "fill_ratio": station.get("bike_fill_ratio"),
                "color": _station_color(station),
                "radius": min(
                    14 if selected_set else 10,
                    max(6 if selected_set else 4, int(round((station.get("capacity") or 20) / 12))),
                ),
            }
        )

    if not map_rows:
        st.info("No stations matched the current legend filter.")
        return

    center_lat = lat_total / len(map_rows)
    center_lon = lon_total / len(map_rows)
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_rows,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        radius_units="pixels",
        radius_min_pixels=4,
        radius_max_pixels=14 if selected_set else 10,
        pickable=True,
        opacity=0.8,
        stroked=True,
        get_line_color=[255, 255, 255, 90],
        line_width_min_pixels=1,
    )
    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=11,
        pitch=0,
    )
    tooltip = {
        "html": (
            "<b>{name}</b><br/>"
            "Zone: {zone}<br/>"
            "Pressure: {pressure_type}<br/>"
            "Bikes: {bikes} | Docks: {docks}<br/>"
            "Bike deficit: {bike_deficit} | Bike surplus: {bike_surplus}<br/>"
            "Dock deficit: {dock_deficit}"
        ),
        "style": {"backgroundColor": "#0f3d3e", "color": "white"},
    }

    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style=pdk.map_styles.CARTO_LIGHT,
        ),
        use_container_width=True,
    )
    st.caption(
        "Red stations are bike-short, green stations have bike surplus, and amber stations are under dock pressure."
    )
    if selected_set:
        st.caption("Map is focused on the station rows currently selected in the tables below.")


def render_map_legend(snapshot: Dict[str, Any]) -> str:
    stations = snapshot.get("stations", [])
    counts = {
        "Bike Shortage": 0,
        "Bike Surplus": 0,
        "Dock Pressure": 0,
        "Balanced": 0,
    }
    for station in stations:
        counts[_station_pressure_type(station)] += 1

    if "map_filter" not in st.session_state:
        st.session_state["map_filter"] = "All"

    st.markdown("#### Pressure Legend")
    st.caption("Hover over a filter to see what it means, then click to isolate that station type on the map.")
    col1, col2, col3, col4, col5 = st.columns(5)
    if col1.button(
        "All",
        use_container_width=True,
        help="Show every station regardless of whether it is under bike pressure, dock pressure, or relatively balanced.",
    ):
        st.session_state["map_filter"] = "All"
    if col2.button(
        f"🔴 Shortage ({counts['Bike Shortage']})",
        use_container_width=True,
        help="Stations at risk of running low on bikes relative to current and near-term demand.",
    ):
        st.session_state["map_filter"] = "Bike Shortage"
    if col3.button(
        f"🟢 Surplus ({counts['Bike Surplus']})",
        use_container_width=True,
        help="Stations with enough extra bikes to potentially donate inventory without immediate service risk.",
    ):
        st.session_state["map_filter"] = "Bike Surplus"
    if col4.button(
        f"🟠 Dock ({counts['Dock Pressure']})",
        use_container_width=True,
        help="Stations at risk of running out of open docks, which can block returns and create dock overflow pressure.",
    ):
        st.session_state["map_filter"] = "Dock Pressure"
    if col5.button(
        f"⚪ Balanced ({counts['Balanced']})",
        use_container_width=True,
        help="Stations without a strong bike shortage, bike surplus, or dock shortage signal right now.",
    ):
        st.session_state["map_filter"] = "Balanced"

    active = st.session_state["map_filter"]
    st.caption(f"Active filter: {active}")
    return active


def render_move_map(result: Dict[str, Any], snapshot: Dict[str, Any]):
    move_plan_steps = result.get("move_plan_steps") or []
    if not move_plan_steps and result.get("recommended_action") not in {"REBALANCE_NOW", "PROTECT_DOCKS"}:
        return

    if not move_plan_steps:
        move_plan_steps = [
            {
                "step_number": 1,
                "source_station": result.get("source_station"),
                "target_station": result.get("target_station"),
                "bikes_to_move": result.get("bikes_to_move"),
            }
        ]

    palette = [
        [15, 61, 62, 220],
        [31, 119, 180, 220],
        [214, 39, 40, 220],
        [44, 160, 44, 220],
    ]
    station_rows = []
    path_rows = []
    lats = []
    lons = []
    for idx, step in enumerate(move_plan_steps, start=1):
        source = _find_station(snapshot, step.get("source_station"))
        target = _find_station(snapshot, step.get("target_station"))
        if not source or not target:
            continue
        color = palette[(idx - 1) % len(palette)]
        lats.extend([float(source["lat"]), float(target["lat"])])
        lons.extend([float(source["lon"]), float(target["lon"])])
        station_rows.extend(
            [
                {
                    "name": source["name"],
                    "zone": source.get("zone"),
                    "lat": float(source["lat"]),
                    "lon": float(source["lon"]),
                    "role": "Step {idx} Source".format(idx=idx),
                    "color": [41, 163, 101, 220],
                    "radius": 200,
                },
                {
                    "name": target["name"],
                    "zone": target.get("zone"),
                    "lat": float(target["lat"]),
                    "lon": float(target["lon"]),
                    "role": "Step {idx} Target".format(idx=idx),
                    "color": [220, 78, 65, 220],
                    "radius": 200,
                },
            ]
        )
        path_rows.append(
            {
                "source_lon": float(source["lon"]),
                "source_lat": float(source["lat"]),
                "target_lon": float(target["lon"]),
                "target_lat": float(target["lat"]),
                "bikes_to_move": step.get("bikes_to_move"),
                "step_label": "Step {idx}".format(idx=idx),
                "color": color,
            }
        )

    if not path_rows:
        st.info("Map path could not be drawn because the live station coordinates were not available.")
        return

    center_lat = sum(lats) / max(len(lats), 1)
    center_lon = sum(lons) / max(len(lons), 1)
    layers = [
        pdk.Layer(
            "LineLayer",
            data=path_rows,
            get_source_position="[source_lon, source_lat]",
            get_target_position="[target_lon, target_lat]",
            get_color="color",
            get_width=6,
            pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=station_rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius="radius",
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 120],
            line_width_min_pixels=2,
        ),
    ]
    tooltip = {
        "html": "<b>{role}</b><br/>{name}<br/>Zone: {zone}",
        "style": {"backgroundColor": "#0f3d3e", "color": "white"},
    }
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=center_lat,
                longitude=center_lon,
                zoom=13,
                pitch=0,
            ),
            tooltip=tooltip,
            map_style=pdk.map_styles.CARTO_LIGHT,
        ),
        use_container_width=True,
    )
    first_source = _find_station(snapshot, move_plan_steps[0].get("source_station")) if move_plan_steps else {}
    first_target = _find_station(snapshot, move_plan_steps[0].get("target_station")) if move_plan_steps else {}
    maps_url = _google_maps_directions_url(first_source, first_target)
    if maps_url:
        st.markdown(f"[Open This Move In Google Maps]({maps_url})")
    if len(path_rows) > 1:
        st.caption("The map shows the coordinated plan corridors. The Google Maps link follows the first step in the plan.")
    else:
        st.caption("The line shows the recommended rebalance corridor from the source station to the target station.")


def render_recommended_moves_map(feed: Dict[str, Any], snapshot: Dict[str, Any]):
    top_moves = feed.get("top_moves") or []
    if not top_moves:
        st.info("No worthwhile live moves are available to draw on the map right now.")
        return

    plan_arc_rows = []
    other_arc_rows = []
    station_rows = []
    lats: List[float] = []
    lons: List[float] = []
    seen_station_points = set()

    for idx, move in enumerate(top_moves, start=1):
        source = _find_station_by_id(snapshot, move.get("source_station_id")) or _find_station(
            snapshot, move.get("source_station")
        )
        target = _find_station_by_id(snapshot, move.get("target_station_id")) or _find_station(
            snapshot, move.get("target_station")
        )
        if not source or not target:
            continue

        in_plan = bool(move.get("in_current_plan"))
        source_arc_color = [26, 127, 72, 210] if in_plan else [100, 116, 139, 42]
        target_arc_color = [185, 52, 42, 210] if in_plan else [100, 116, 139, 42]
        path_width = 4 if in_plan else 1.2

        source_lat = float(source["lat"])
        source_lon = float(source["lon"])
        target_lat = float(target["lat"])
        target_lon = float(target["lon"])
        lats.extend([source_lat, target_lat])
        lons.extend([source_lon, target_lon])

        arc_row = (
            {
                "rank": move.get("rank", idx),
                "source_station": source.get("name"),
                "target_station": target.get("name"),
                "source_lon": source_lon,
                "source_lat": source_lat,
                "target_lon": target_lon,
                "target_lat": target_lat,
                "bikes_to_move": move.get("bikes_to_move"),
                "score": move.get("benefit_score"),
                "travel_time_minutes": move.get("travel_time_minutes"),
                "traffic_delay_minutes": move.get("traffic_delay_minutes"),
                "plan_state": "In current plan" if in_plan else "Worthwhile next option",
                "label": "Rank {rank}: {source} -> {target}".format(
                    rank=move.get("rank", idx),
                    source=source.get("name"),
                    target=target.get("name"),
                ),
                "meta_line_1": "Bikes: {count} | Score: {score}".format(
                    count=move.get("bikes_to_move"),
                    score=move.get("benefit_score"),
                ),
                "meta_line_2": "Travel: {travel} min (+{delay} traffic) | {state}".format(
                    travel=move.get("travel_time_minutes"),
                    delay=move.get("traffic_delay_minutes"),
                    state="Current plan" if in_plan else "Next option",
                ),
                "source_color": source_arc_color,
                "target_color": target_arc_color,
                "width": path_width,
            }
        )
        if in_plan:
            plan_arc_rows.append(arc_row)
        else:
            other_arc_rows.append(arc_row)

        source_key = ("source", source.get("name"))
        if source_key not in seen_station_points:
            seen_station_points.add(source_key)
            station_rows.append(
                {
                    "name": source.get("name"),
                    "zone": source.get("zone"),
                    "lat": source_lat,
                    "lon": source_lon,
                    "role": "Donor station",
                    "label": "Donor station",
                    "meta_line_1": source.get("name"),
                    "meta_line_2": "Zone: {zone}".format(zone=source.get("zone")),
                    "color": [41, 163, 101, 220],
                    "radius": 9,
                }
            )

        target_key = ("target", target.get("name"))
        if target_key not in seen_station_points:
            seen_station_points.add(target_key)
            station_rows.append(
                {
                    "name": target.get("name"),
                    "zone": target.get("zone"),
                    "lat": target_lat,
                    "lon": target_lon,
                    "role": "Target station",
                    "label": "Target station",
                    "meta_line_1": target.get("name"),
                    "meta_line_2": "Zone: {zone}".format(zone=target.get("zone")),
                    "color": [220, 78, 65, 220],
                    "radius": 9,
                }
            )

    if not plan_arc_rows and not other_arc_rows:
        st.info("The live shortlist could not be mapped because station coordinates were unavailable.")
        return

    center_lat = sum(lats) / max(len(lats), 1)
    center_lon = sum(lons) / max(len(lons), 1)
    map_zoom = _fit_move_map_zoom(lats, lons)
    layers = []
    if other_arc_rows:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                data=other_arc_rows,
                get_source_position="[source_lon, source_lat]",
                get_target_position="[target_lon, target_lat]",
                get_source_color="source_color",
                get_target_color="target_color",
                get_width="width",
                width_units="pixels",
                opacity=0.28,
                pickable=True,
                auto_highlight=False,
                width_min_pixels=1,
                width_max_pixels=2,
            )
        )
    if plan_arc_rows:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                data=plan_arc_rows,
                get_source_position="[source_lon, source_lat]",
                get_target_position="[target_lon, target_lat]",
                get_source_color="source_color",
                get_target_color="target_color",
                get_width="width",
                width_units="pixels",
                opacity=0.95,
                pickable=True,
                auto_highlight=False,
                width_min_pixels=2,
                width_max_pixels=5,
            )
        )
    layers.extend([
        pdk.Layer(
            "ScatterplotLayer",
            data=station_rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius="radius",
            radius_units="pixels",
            radius_min_pixels=8,
            radius_max_pixels=10,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 110],
            line_width_min_pixels=2,
        ),
    ])
    tooltip = {
        "html": (
            "<b>{label}</b><br/>"
            "{meta_line_1}<br/>"
            "{meta_line_2}"
        ),
        "style": {"backgroundColor": "#0f3d3e", "color": "white"},
    }
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=center_lat,
                longitude=center_lon,
                zoom=map_zoom,
                pitch=0,
            ),
            tooltip=tooltip,
            map_style=pdk.map_styles.CARTO_LIGHT,
        ),
        use_container_width=True,
    )
    st.caption(
        "Green nodes are donor stations and red nodes are target stations. Darker arcs belong to the current plan, while the lighter arcs show other worthwhile live moves without washing out the basemap."
    )


def render_demand_outlook(result: Dict[str, Any]):
    time_context = result.get("time_context") or {}
    horizon = int(time_context.get("forecast_horizon_minutes", 90) or 90)
    st.markdown("##### {window} Demand Outlook".format(window=forecast_window_label(time_context).title()))
    st.caption(
        "How the source and target are expected to behave over the next {window} minutes based on the current time window and historical demand profile.".format(
            window=horizon
        )
    )
    rows = []
    for role in ("Source", "Target"):
        key = role.lower()
        current = int(result.get(f"{key}_bikes_available") or 0)
        projected = int(result.get(f"{key}_projected_bikes_90m") or 0)
        delta = projected - current
        rows.append(
            {
                "Role": role,
                "Station": result.get(f"{key}_station") or f"{role} station",
                "Current Bikes": current,
                "Projected Bikes": projected,
                "Net Change": "{sign}{value}".format(sign="+" if delta > 0 else "", value=delta),
                "Flow": str(result.get(f"{key}_historical_direction", "unknown")).title(),
                "Expected Pickups": int(result.get(f"{key}_expected_pickups_90m") or 0),
                "Expected Returns": int(result.get(f"{key}_expected_returns_90m") or 0),
                "Projected Shortage": int(result.get(f"{key}_projected_bike_shortage") or 0),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_intent_summary(intent_profile: Dict[str, Any]):
    if not intent_profile:
        st.info("No parsed intent profile was returned for this request.")
        return

    constraints = intent_profile.get("constraints") or {}
    priorities = intent_profile.get("priorities") or {}
    focus = intent_profile.get("focus") or {}
    request_type = str(intent_profile.get("request_type", "unknown")).replace("_", " ").title()
    parse_status = str(intent_profile.get("intent_parse_status") or intent_profile.get("parser_mode") or "unknown")
    parse_status_label = "LLM Parse" if parse_status == "llm_success" else "Heuristic Fallback"
    multi_step_allowed = "Yes" if int(intent_profile.get("plan_size_preference", 1) or 1) > 1 else "No"

    top_cols = st.columns(4)
    top_cols[0].metric("Request Type", request_type)
    top_cols[1].metric("Preferred Plan Size", intent_profile.get("plan_size_preference", 1))
    top_cols[2].metric("Multi-Step Allowed", multi_step_allowed)
    top_cols[3].metric("Interpretation Status", parse_status_label)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Active Constraints**")
        constraint_rows = []
        if constraints.get("max_move_size_bikes") is not None:
            constraint_rows.append({"Constraint": "Max move size", "Value": f"{constraints.get('max_move_size_bikes')} bikes"})
        if constraints.get("avoid_reusing_same_source"):
            constraint_rows.append({"Constraint": "Source reuse", "Value": "Avoid repeating the same donor"})
        if constraints.get("require_practical_distance"):
            constraint_rows.append({"Constraint": "Distance", "Value": "Keep moves practical"})
        if constraints.get("same_zone_preferred"):
            constraint_rows.append({"Constraint": "Same-zone preference", "Value": "Prefer same-zone moves"})
        if constraint_rows:
            st.dataframe(pd.DataFrame(constraint_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No explicit hard constraints were parsed from this request.")

    with right:
        st.markdown("**Priority Weights**")
        priority_rows = []
        for label, key in (
            ("Projected shortage", "projected_shortage_weight"),
            ("Source protection", "source_protection_weight"),
            ("Distance sensitivity", "distance_sensitivity"),
            ("Traffic sensitivity", "traffic_sensitivity"),
        ):
            value = str(priorities.get(key, "medium")).title()
            if value != "Medium":
                priority_rows.append({"Priority": label, "Weight": value})
        if priority_rows:
            st.dataframe(pd.DataFrame(priority_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("The request did not push any priority above the default medium weighting.")

    st.caption(
        "Focus: {zones} | {stations} | time horizon preference: {horizon}".format(
            zones=", ".join(focus.get("zones") or []) or "system-wide zones",
            stations=", ".join(focus.get("stations") or []) or "no station-specific focus",
            horizon=focus.get("time_horizon_preference", "system_default"),
        )
    )


def render_zone_forecast_strip(demand: Dict[str, Any]):
    preview = demand.get("zone_forecast_preview") or []
    time_context = demand.get("time_context") or {}
    if not preview:
        return

    st.subheader("Next 12 Hours of Bike Demand")
    st.caption(
        "These charts estimate how many bikes riders are likely to want in each core zone over the next 12 hours. "
        "They update from the same New York local clock and forecast logic used by the recommendation engine."
    )
    st.caption(
        "Forecast engine: {name} | Current New York time: {time}".format(
            name=demand.get("model_display_name", "Demand model"),
            time=format_new_york_time(time_context.get("local_timestamp")),
        )
    )
    if str(demand.get("model_family", "")) == "lightgbm_regressor":
        st.success(
            "These estimates are coming from a LightGBMRegressor forecast model that uses zone, hour-of-day, weekday/weekend, and peak-window features."
        )
    else:
        st.info(
            "These demand estimates are based on the current New York time plus historical trip patterns. "
            "This version is using a regularized baseline forecast, not a separately trained ML model file."
        )

    rows = [st.columns(3, gap="medium"), st.columns(2, gap="medium")]
    all_cols = rows[0] + rows[1]
    for col, zone_entry in zip(all_cols, preview[:5]):
        with col:
            zone = zone_entry.get("zone", "Zone")
            chart_rows = []
            for point in zone_entry.get("points", []):
                chart_rows.append(
                    {
                        "Hour": point.get("label"),
                        "Estimated Bike Demand": int(point.get("estimated_bike_demand") or 0),
                    }
                )
            chart_frame = pd.DataFrame(chart_rows).set_index("Hour")
            with st.container(border=True):
                st.markdown("**{zone}**".format(zone=zone))
                direction = str(zone_entry.get("current_direction", "unknown")).title()
                current_demand = int(zone_entry.get("current_estimated_bike_demand") or 0)
                current_returns = int(zone_entry.get("current_estimated_returns") or 0)
                current_net = int(zone_entry.get("current_net_bikes") or 0)
                st.caption(
                    "Current hour: {hour} | riders likely want about {demand} bikes | {direction}".format(
                        hour=zone_entry.get("current_hour_label", "unknown"),
                        demand=current_demand,
                        direction=direction,
                    )
                )
                st.line_chart(chart_frame, use_container_width=True, height=180)
                st.caption(
                    "Expected returns: {returns} bikes | net change: {net:+d} bikes this hour.".format(
                        returns=current_returns,
                        net=current_net,
                    )
                )


def ensure_zone_forecast_data(
    demand: Dict[str, Any],
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
) -> Dict[str, Any]:
    if demand.get("zone_forecast_preview"):
        return demand
    try:
        from services.demand_model import build_demand_context

        rebuilt = build_demand_context(snapshot, weather)
        if rebuilt.get("zone_forecast_preview"):
            return rebuilt
    except Exception:
        pass
    return demand


def render_score_breakdown(result: Dict[str, Any]):
    breakdown = result.get("score_breakdown") or {}
    if not breakdown:
        st.info("Score breakdown is not available for this result.")
        return
    ranked_items = sorted(
        breakdown.items(),
        key=lambda item: abs(float(item[1] or 0)),
        reverse=True,
    )[:8]
    chart_frame = pd.DataFrame(
        {"Impact": [float(value or 0) for _, value in ranked_items]},
        index=[label for label, _ in ranked_items],
    )
    st.markdown("##### Move Score Breakdown")
    st.bar_chart(chart_frame, use_container_width=True, height=220)
    st.caption("Positive bars support the move. Negative bars are the main operational constraints.")


def render_recommended_moves_tab(snapshot: Dict[str, Any]):
    st.subheader("Recommended Moves")
    st.caption(
        "This tab keeps a live operator feed of the strongest current rebalancing opportunities. "
        "It updates automatically every hour, does not require a prompt, and only surfaces moves that clear the app's value threshold. "
        "Mr. Know It All uses Qwen to explain why these moves matter right now."
    )

    with st.container(border=True):
        st.caption(
            "Refresh cadence: hourly. This feed now stays aligned with the same hour-by-hour forecast rhythm used elsewhere in the app."
        )
        st.caption(
            "The app decides how many moves are worth showing right now. Tiny low-value moves are filtered out automatically, "
            "so this feed behaves more like an operator shortlist than a raw candidate dump."
        )

    refresh_seconds = 3600

    @st.fragment(run_every=refresh_seconds)
    def _render_recommended_moves_live():
        feed = load_recommended_moves()
        time_context = feed.get("time_context") or {}
        optimization_summary = feed.get("optimization_summary") or {}
        top_moves = feed.get("top_moves") or []
        move_plan_steps = feed.get("move_plan_steps") or []
        traffic = feed.get("traffic") or {}
        weather = feed.get("weather") or {}
        ai_breakdown = feed.get("ai_breakdown") or {}

        metric_cols = st.columns(5)
        metric_cols[0].metric("Plan Type", str(feed.get("plan_type", "unknown")).replace("_", " ").title())
        metric_cols[1].metric("Plan Steps", feed.get("plan_step_count", 0))
        metric_cols[2].metric("Total Bikes", prettify_number(feed.get("plan_total_bikes")))
        metric_cols[3].metric("Worthwhile Moves", len(top_moves))
        metric_cols[4].metric("Forecast Window", forecast_window_label(time_context).title())

        with st.container(border=True):
            st.markdown("**Current Feed Status**")
            st.write(
                "Snapshot time (New York): {snapshot} | Feed refreshed at: {updated}".format(
                    snapshot=format_new_york_time(feed.get("snapshot_at")),
                    updated=format_new_york_time(feed.get("updated_at")),
                )
            )
            st.write(
                "Weather: {headline} | Traffic: {traffic}".format(
                    headline=weather.get("headline", "Unknown"),
                    traffic=traffic.get("summary", "Traffic layer unavailable"),
                )
            )
            st.caption(
                "Plan-size rationale: {reason}".format(
                    reason=optimization_summary.get(
                        "reason_plan_size_was_optimal",
                        "No optimizer rationale is available for this feed.",
                    )
                )
            )
            stopping = optimization_summary.get("stopping_factors") or []
            if stopping:
                st.caption("Stopping factors: " + ", ".join(stopping))
            if len(top_moves) > len(move_plan_steps):
                st.caption(
                    "The shortlist below can contain more moves than the current selected plan. "
                    "That is intentional: the plan shows the strongest coordinated set right now, while the list shows other worthwhile next opportunities."
                )

        main_col, ai_col = st.columns([1.45, 0.9], gap="large")

        with main_col:
            if move_plan_steps:
                st.markdown("#### Current Highest-Value Plan")
                plan_rows = []
                for step in move_plan_steps:
                    plan_rows.append(
                        {
                            "Step": step.get("step_number"),
                            "Action": format_decision_label(step.get("recommended_action")),
                            "Source": step.get("source_station"),
                            "Target": step.get("target_station"),
                            "Bikes": step.get("bikes_to_move"),
                            "Distance (mi)": step.get("travel_distance_miles"),
                            "Travel (min)": step.get("travel_time_minutes"),
                            "Traffic Delay": step.get("traffic_delay_minutes"),
                            "Plan Score": step.get("plan_adjusted_score"),
                        }
                    )
                st.dataframe(pd.DataFrame(plan_rows), use_container_width=True, hide_index=True)
            else:
                st.info(feed.get("plan_summary", "No live rebalancing moves are justified right now."))

            st.markdown("#### Worthwhile Live Move Opportunities")
            if top_moves:
                move_rows = []
                horizon_label = forecast_window_label(time_context)
                for move in top_moves:
                    move_rows.append(
                        {
                            "Rank": move.get("rank"),
                            "Action": format_decision_label(move.get("recommended_action")),
                            "Source": move.get("source_station"),
                            "Source Zone": move.get("source_zone"),
                            "Target": move.get("target_station"),
                            "Target Zone": move.get("target_zone"),
                            "Bikes": move.get("bikes_to_move"),
                            "In Current Plan": "Yes" if move.get("in_current_plan") else "",
                            "Distance (mi)": move.get("travel_distance_miles"),
                            "Travel (min)": move.get("travel_time_minutes"),
                            "Traffic Delay": move.get("traffic_delay_minutes"),
                            f"Target {horizon_label} Shortage": move.get("target_projected_bike_shortage"),
                            f"Source {horizon_label} Risk": move.get("source_projected_bike_shortage"),
                            "Target Flow": str(move.get("target_historical_direction", "unknown")).title(),
                            "Score": move.get("benefit_score"),
                        }
                    )
                st.dataframe(pd.DataFrame(move_rows), use_container_width=True, hide_index=True)
                st.caption(
                    "These moves are refreshed automatically from the live system state. "
                    "Rows marked `Yes` are currently inside the feed's best coordinated plan."
                )
            else:
                st.info("No strong live moves are available right now.")

        with ai_col:
            with st.container(border=True):
                st.markdown("#### Mr. Know It All")
                st.caption(
                    "AI breakdown by {model}{fallback}".format(
                        model=ai_breakdown.get("model_label", "qwen3:8b"),
                        fallback=" | deterministic fallback" if ai_breakdown.get("fallback_mode") else "",
                    )
                )
                st.markdown(
                    ai_breakdown.get(
                        "text",
                        "Mr. Know It All is still pulling the current operator briefing together.",
                    )
                )
            with st.container(border=True):
                st.markdown("#### Live Move Map")
                render_recommended_moves_map(feed, snapshot)

    _render_recommended_moves_live()


def render_system_diagram(traffic: Dict[str, Any], demand: Dict[str, Any]):
    time_context = demand.get("time_context") or {}
    traffic_summary = traffic.get("summary") or "Traffic falls back to distance-only routing pressure."
    demand_model = demand.get("model_display_name", "LightGBM demand regressor")
    demand_source = demand.get("profile_source", "historical demand profiles")
    forecast_window = forecast_window_label(time_context).title()

    nodes = [
        {
            "id": "prompt",
            "title": "Optional Prompt Request",
            "subtitle": "Experimental `/decide` API path",
            "group": "entry",
            "file": "streamlit_app.py + app.py",
            "summary": "This path starts only when someone calls the optional prompt-driven backend route. The main Streamlit workflow is now feed-driven, but the backend still supports prompted one-off decision requests for experiments and full trace capture.",
            "inputs": "Natural-language request + optional evidence signals",
            "outputs": "POST /decide request",
            "math": "No planning math happens here. This is the interactive entry point.",
        },
        {
            "id": "intent",
            "title": "Intent Parser",
            "subtitle": "LLM call #1 -> structured request JSON",
            "group": "llm",
            "file": "services/orchestration.py + Config/llm.py",
            "summary": "The first LLM call parses the request into request type, priorities, constraints, and focus so the planner can stay deterministic.",
            "inputs": "Natural-language request",
            "outputs": "IntentProfile JSON",
            "math": "Schema-constrained parse with heuristic fallback if the model returns nothing usable.",
        },
        {
            "id": "feed",
            "title": "Recommended Feed Trigger",
            "subtitle": "Timer-driven /recommended-moves path",
            "group": "feed",
            "file": "streamlit_app.py + app.py",
            "summary": "This path powers the Recommended Moves tab. It does not wait for a prompt, and it should be read as an always-on network scan rather than a conversational request.",
            "inputs": "Hourly refresh cadence",
            "outputs": "Live operator feed request",
            "math": "The app asks the backend for worthwhile opportunities without user text.",
        },
        {
            "id": "feedlogic",
            "title": "Feed Request Builder",
            "subtitle": "Default network-assessment mode",
            "group": "feed",
            "file": "services/orchestration.py",
            "summary": "The feed uses a built-in broad network-assessment request and skips the conversational intent-parser step. It exists to surface current worthwhile moves automatically.",
            "inputs": "Timed feed refresh",
            "outputs": "Structured network-assessment planning request",
            "math": "The feed sets request_type=network_assessment and asks for ranked worthwhile opportunities.",
        },
        {
            "id": "context",
            "title": "Live Context Pull",
            "subtitle": "GBFS + Weather + 511NY + clock",
            "group": "data",
            "file": "services/mobility_data.py",
            "summary": "Both paths share the same live context layer. The backend pulls Citi Bike station state, weather, traffic, and the current New York local time.",
            "inputs": "GBFS, NWS, 511NY, current local time",
            "outputs": "Stations, weather context, traffic context, time context",
            "math": "bike_deficit=max(capacity*0.35-bikes,0); bike_surplus=max(bikes-capacity*0.55,0); dock_deficit=max(capacity*0.30-docks,0).",
        },
        {
            "id": "forecast",
            "title": "Demand Forecasting",
            "subtitle": "{model} | {window}".format(model=demand_model, window=forecast_window),
            "group": "forecast",
            "file": "services/demand_model.py",
            "summary": "Zone-level ML demand is translated into station-level expected pickups, returns, and projected shortages using live station state.",
            "inputs": "Historical demand from {source}".format(source=demand_source),
            "outputs": "Station forecasts and demand summaries",
            "math": "expected_pickups=capacity*pickup_pressure*0.12*station_adjustment*cycle_factor; projected_bikes=current-pickups+returns.",
        },
        {
            "id": "graph",
            "title": "Neo4j Context Graph",
            "subtitle": "Working state + memory",
            "group": "graph",
            "file": "services/graph.py",
            "summary": "Neo4j is where the live state, parsed intent, time context, and station forecasts are connected before move selection. It is part of the working loop, not only the audit trail.",
            "inputs": "Intent, live stations, traffic, weather, forecasts",
            "outputs": "Graph-derived candidate station pairs",
            "math": "Cypher ranks stressed targets and nearby donors using live deficits, projected shortage, and a distance ceiling.",
        },
        {
            "id": "scoring",
            "title": "Move Scoring",
            "subtitle": "Deterministic candidate ranking",
            "group": "planning",
            "file": "services/orchestration.py",
            "summary": "Every candidate move gets a readable score from shortage relief, move size, source protection, distance, weather, traffic, and intent priorities.",
            "inputs": "Candidate pairs + forecasts + traffic + priorities",
            "outputs": "Ranked move options",
            "math": "benefit_score = target pressure + move size + bonuses - distance - traffic - source protection - fill penalties.",
        },
        {
            "id": "optimizer",
            "title": "Plan Optimizer",
            "subtitle": "Natural plan size",
            "group": "planning",
            "file": "services/orchestration.py",
            "summary": "The planner chooses whether the best response is monitor, one move, or several coordinated moves based on marginal value and constraints.",
            "inputs": "Ranked move options + residual station state",
            "outputs": "MovePlan, stopping factors, marginal next move value",
            "math": "adjusted_score = scaled benefit - repetition penalty - complexity penalty - diminishing returns.",
        },
        {
            "id": "explain",
            "title": "Full Decision Explanation",
            "subtitle": "LLM explanation branch for prompted decisions",
            "group": "llm",
            "file": "services/orchestration.py + Config/llm.py",
            "summary": "This is the fuller explanation branch used when the backend produces a complete prompted decision response. The live feed uses a shorter side-panel breakdown instead of this full decision-response step.",
            "inputs": "Chosen plan, top candidates, rules, precedents",
            "outputs": "Operator-facing reasoning text",
            "math": "Grounded explanation with deterministic fallback if the model response is weak.",
        },
        {
            "id": "feedai",
            "title": "Mr. Know It All",
            "subtitle": "Qwen side-panel breakdown for the feed",
            "group": "llm",
            "file": "services/orchestration.py + Config/llm.py",
            "summary": "The Recommended Moves tab now uses Qwen to write a short operator-facing breakdown that justifies the current shortlist and explains why the plan stopped where it did.",
            "inputs": "Selected live plan, worthwhile moves, traffic, weather, optimizer rationale",
            "outputs": "Side-panel AI explanation on the Recommended Moves tab",
            "math": "Short grounded summary with deterministic fallback if the model is unavailable or too slow.",
        },
        {
            "id": "trace",
            "title": "Decision Trace",
            "subtitle": "Persisted Neo4j memory",
            "group": "memory",
            "file": "services/graph.py",
            "summary": "The prompt path writes a full decision trace into Neo4j: intent, move plan, rules, traffic events, forecasts, optimizer rationale, and final explanation.",
            "inputs": "Decision, plan, rules, forecasts, intent, context",
            "outputs": "Readable graph memory for later retrieval",
            "math": "Stable schema, variable connected instances such as stations, steps, constraints, and traffic events.",
        },
        {
            "id": "feedui",
            "title": "Recommended Moves Tab",
            "subtitle": "Live operator shortlist",
            "group": "memory",
            "file": "streamlit_app.py",
            "summary": "The feed path stops here. It surfaces worthwhile moves, the current highest-value plan, and Mr. Know It All's side-panel breakdown without requiring a prompt or a full decision-trace write on every refresh.",
            "inputs": "Optimized live shortlist",
            "outputs": "Auto-refreshing ranked move feed",
            "math": "Low-value tiny moves are filtered out before the shortlist is shown.",
        },
    ]

    component_id = "system-flow-" + str(int(datetime.now().timestamp() * 1000))
    component_html = """
    <div id="__ID__" class="cg-diagram-shell">
      <style>
        .cg-diagram-shell {
          background: linear-gradient(180deg, #f8fbfb 0%, #ffffff 100%);
          border: 1px solid rgba(15, 61, 62, 0.10);
          border-radius: 24px;
          padding: 1rem;
          font-family: "Inter", sans-serif;
          color: #1f2937;
        }
        .cg-diagram-head {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 1rem;
          margin-bottom: 0.85rem;
        }
        .cg-diagram-head h3 {
          margin: 0;
          font-size: 1.15rem;
          color: #0f172a;
        }
        .cg-diagram-head p {
          margin: 0.3rem 0 0 0;
          color: #526071;
          font-size: 0.94rem;
          line-height: 1.45;
          max-width: 56rem;
        }
        .cg-tool-badge {
          align-self: center;
          border-radius: 999px;
          background: rgba(15, 61, 62, 0.08);
          color: #135b5f;
          font-size: 0.8rem;
          font-weight: 700;
          padding: 0.35rem 0.75rem;
          white-space: nowrap;
        }
        .cg-toolbar {
          display: flex;
          gap: 0.5rem;
          flex-wrap: wrap;
          margin-bottom: 0.8rem;
        }
        .cg-filter {
          border: 1px solid rgba(15, 61, 62, 0.14);
          background: white;
          color: #334155;
          border-radius: 999px;
          padding: 0.42rem 0.8rem;
          font-size: 0.82rem;
          font-weight: 700;
          cursor: pointer;
          transition: all 0.18s ease;
        }
        .cg-filter.active {
          background: #135b5f;
          color: white;
          border-color: #135b5f;
        }
        .cg-layout {
          display: grid;
          grid-template-columns: minmax(0, 1.7fr) minmax(320px, 0.85fr);
          gap: 1rem;
        }
        .cg-canvas {
          border: 1px solid rgba(15, 61, 62, 0.08);
          background: linear-gradient(180deg, rgba(19, 91, 95, 0.03) 0%, #ffffff 22%);
          border-radius: 22px;
          padding: 1rem;
          min-height: 690px;
        }
        .cg-panel {
          border: 1px solid rgba(15, 61, 62, 0.08);
          background: #ffffff;
          border-radius: 22px;
          padding: 1rem;
          min-height: 690px;
        }
        .cg-panel-kicker {
          color: #0f766e;
          font-size: 0.8rem;
          font-weight: 800;
          letter-spacing: 0.08em;
          text-transform: uppercase;
        }
        .cg-panel h4 {
          margin: 0.25rem 0 0.35rem 0;
          font-size: 1.35rem;
          line-height: 1.15;
          color: #0f172a;
        }
        .cg-panel-subtitle {
          color: #64748b;
          font-size: 0.95rem;
          line-height: 1.4;
          margin-bottom: 0.75rem;
        }
        .cg-panel-tag {
          display: inline-flex;
          align-items: center;
          border-radius: 999px;
          padding: 0.3rem 0.7rem;
          font-size: 0.78rem;
          font-weight: 700;
          margin-bottom: 0.8rem;
        }
        .cg-section {
          padding-top: 0.7rem;
          margin-top: 0.7rem;
          border-top: 1px solid rgba(15, 61, 62, 0.08);
        }
        .cg-section-title {
          color: #334155;
          font-size: 0.8rem;
          font-weight: 800;
          letter-spacing: 0.05em;
          text-transform: uppercase;
          margin-bottom: 0.22rem;
        }
        .cg-section-body {
          color: #4b5563;
          font-size: 0.94rem;
          line-height: 1.55;
        }
        .cg-caption {
          color: #64748b;
          font-size: 0.83rem;
          margin-top: 0.8rem;
          line-height: 1.45;
        }
        .cg-board {
          display: grid;
          grid-template-columns: minmax(230px, 0.95fr) minmax(280px, 1.1fr) minmax(230px, 0.95fr);
          grid-template-rows: minmax(250px, auto) minmax(250px, auto);
          gap: 1rem;
          align-items: stretch;
        }
        .cg-stage-card {
          border: 1px solid rgba(15, 61, 62, 0.10);
          border-radius: 22px;
          background: #ffffff;
          padding: 0.95rem;
          box-shadow: 0 16px 35px rgba(15, 23, 42, 0.05);
          transition: opacity 0.14s ease, transform 0.14s ease, border-color 0.14s ease;
        }
        .cg-stage-card.is-muted {
          opacity: 0.28;
        }
        .cg-stage-card.core {
          grid-column: 2;
          grid-row: 1 / span 2;
          background: linear-gradient(180deg, rgba(19,91,95,0.05) 0%, #ffffff 30%);
        }
        .cg-stage-card.prompt-path {
          grid-column: 1;
          grid-row: 1;
        }
        .cg-stage-card.prompt-output {
          grid-column: 3;
          grid-row: 1;
        }
        .cg-stage-card.feed-path {
          grid-column: 1;
          grid-row: 2;
        }
        .cg-stage-card.feed-output {
          grid-column: 3;
          grid-row: 2;
        }
        .cg-stage-topline {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 0.75rem;
          margin-bottom: 0.8rem;
        }
        .cg-stage-title {
          margin: 0;
          color: #0f172a;
          font-size: 1rem;
          font-weight: 800;
        }
        .cg-stage-badge {
          display: inline-flex;
          align-items: center;
          border-radius: 999px;
          padding: 0.25rem 0.62rem;
          font-size: 0.72rem;
          font-weight: 800;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          white-space: nowrap;
        }
        .cg-stage-copy {
          color: #64748b;
          font-size: 0.86rem;
          line-height: 1.5;
          margin-bottom: 0.85rem;
        }
        .cg-flow-row {
          display: flex;
          align-items: center;
          gap: 0.5rem;
          flex-wrap: wrap;
        }
        .cg-flow-row + .cg-flow-row,
        .cg-core-stack + .cg-core-foot {
          margin-top: 0.65rem;
        }
        .cg-core-stack {
          display: flex;
          flex-direction: column;
          gap: 0.55rem;
        }
        .cg-node-btn {
          display: flex;
          flex-direction: column;
          align-items: flex-start;
          gap: 0.18rem;
          min-width: 0;
          border-radius: 18px;
          padding: 0.8rem 0.88rem;
          border: 1px solid rgba(15, 61, 62, 0.12);
          background: #ffffff;
          color: #0f172a;
          text-align: left;
          cursor: pointer;
          transition: transform 0.12s ease, box-shadow 0.12s ease, border-color 0.12s ease, opacity 0.12s ease;
          box-shadow: 0 10px 24px rgba(15, 23, 42, 0.05);
          font: inherit;
        }
        .cg-node-btn:hover {
          transform: translateY(-1px);
          box-shadow: 0 12px 26px rgba(15, 23, 42, 0.08);
        }
        .cg-node-btn.is-active {
          border-color: #0f172a;
          box-shadow: 0 16px 28px rgba(15, 23, 42, 0.12);
        }
        .cg-node-btn.is-muted {
          opacity: 0.26;
          pointer-events: none;
        }
        .cg-node-btn[data-group="entry"] { border-left: 5px solid #f59e0b; }
        .cg-node-btn[data-group="feed"] { border-left: 5px solid #14b8a6; }
        .cg-node-btn[data-group="data"] { border-left: 5px solid #2563eb; }
        .cg-node-btn[data-group="forecast"] { border-left: 5px solid #d97706; }
        .cg-node-btn[data-group="graph"] { border-left: 5px solid #10b981; }
        .cg-node-btn[data-group="planning"] { border-left: 5px solid #ef4444; }
        .cg-node-btn[data-group="llm"] { border-left: 5px solid #7c3aed; }
        .cg-node-btn[data-group="memory"] { border-left: 5px solid #475569; }
        .cg-node-title {
          font-size: 0.95rem;
          font-weight: 800;
          line-height: 1.2;
        }
        .cg-node-subtitle {
          color: #64748b;
          font-size: 0.78rem;
          line-height: 1.35;
        }
        .cg-arrow {
          color: #94a3b8;
          font-size: 1rem;
          font-weight: 800;
          flex: 0 0 auto;
        }
        .cg-join-note {
          display: inline-flex;
          align-items: center;
          border-radius: 999px;
          background: rgba(15, 61, 62, 0.07);
          color: #135b5f;
          font-size: 0.72rem;
          font-weight: 800;
          padding: 0.32rem 0.6rem;
          margin-top: 0.65rem;
        }
        .cg-core-divider {
          display: flex;
          justify-content: center;
          color: #94a3b8;
          font-size: 0.9rem;
          font-weight: 800;
          line-height: 1;
        }
        .cg-core-foot {
          color: #526071;
          font-size: 0.82rem;
          line-height: 1.5;
          border-top: 1px solid rgba(15, 61, 62, 0.08);
          padding-top: 0.7rem;
        }
        .cg-mini-note {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.55rem;
          margin-top: 0.9rem;
        }
        .cg-mini-card {
          border: 1px solid rgba(15, 61, 62, 0.08);
          border-radius: 16px;
          background: #fbfdfd;
          padding: 0.7rem 0.75rem;
        }
        .cg-mini-card strong {
          display: block;
          color: #0f172a;
          font-size: 0.9rem;
          margin-bottom: 0.18rem;
        }
        .cg-mini-card span {
          color: #64748b;
          font-size: 0.8rem;
          line-height: 1.4;
        }
      </style>

      <div class="cg-diagram-head">
        <div>
          <h3>Interactive End-To-End System Flow</h3>
          <p>This view splits the architecture into two entry paths: the main hourly Recommended Moves feed used in the app, and an optional prompt-driven backend path used for experiments and full decision traces. Click a node to inspect what it does, which file owns it, what goes in and out, and the key logic or math.</p>
        </div>
        <div class="cg-tool-badge">Chosen approach: lightweight split-flow diagram</div>
      </div>

      <div class="cg-toolbar">
        <button class="cg-filter active" data-filter="all">All</button>
        <button class="cg-filter" data-filter="prompt">Prompted decision path</button>
        <button class="cg-filter" data-filter="feed">Recommended feed path</button>
        <button class="cg-filter" data-filter="core">Shared planning core</button>
      </div>

      <div class="cg-layout">
        <div class="cg-canvas">
          <div class="cg-board">
            <section class="cg-stage-card prompt-path" data-section="prompt">
              <div class="cg-stage-topline">
                <h4 class="cg-stage-title">Optional Prompt API Path</h4>
                <span class="cg-stage-badge" style="background: rgba(245, 158, 11, 0.12); color: #b45309;">Backend `/decide`</span>
              </div>
              <div class="cg-stage-copy">This row starts only when someone sends a prompted request to the backend. It is kept for experiments, evaluation, and full decision-trace capture.</div>
              <div class="cg-flow-row" id="__ID__-prompt-lane"></div>
              <div class="cg-join-note">Then it joins the shared planning core</div>
            </section>

            <section class="cg-stage-card core" data-section="core">
              <div class="cg-stage-topline">
                <h4 class="cg-stage-title">Shared Planning Core</h4>
                <span class="cg-stage-badge" style="background: rgba(16, 185, 129, 0.12); color: #047857;">Used by both flows</span>
              </div>
              <div class="cg-stage-copy">Both entry paths converge here. This is where the backend actually does the operational work: pulling live context, forecasting demand, querying Neo4j, scoring candidates, and choosing a plan size naturally.</div>
              <div class="cg-core-stack" id="__ID__-core-lane"></div>
              <div class="cg-core-foot">The Recommended Moves feed shares this same core, but it skips the prompt-specific intent parser and explanation LLM. That is why the two tabs are related, but not the same flow.</div>
            </section>

            <section class="cg-stage-card prompt-output" data-section="prompt">
              <div class="cg-stage-topline">
                <h4 class="cg-stage-title">Prompt Outputs</h4>
                <span class="cg-stage-badge" style="background: rgba(124, 58, 237, 0.12); color: #6d28d9;">Explanation + Trace</span>
              </div>
              <div class="cg-stage-copy">After optimization, only the prompt path continues into the fuller explanation branch and the full persisted decision trace.</div>
              <div class="cg-flow-row" id="__ID__-prompt-output-lane"></div>
            </section>

            <section class="cg-stage-card feed-path" data-section="feed">
              <div class="cg-stage-topline">
                <h4 class="cg-stage-title">Recommended Moves Feed</h4>
                <span class="cg-stage-badge" style="background: rgba(20, 184, 166, 0.12); color: #0f766e;">Hourly refresh</span>
              </div>
              <div class="cg-stage-copy">This row does not wait for a human prompt. It is an hourly network scan that keeps asking, “What looks worth doing right now?”</div>
              <div class="cg-flow-row" id="__ID__-feed-lane"></div>
              <div class="cg-join-note">Then it joins the shared planning core</div>
            </section>

            <section class="cg-stage-card feed-output" data-section="feed">
              <div class="cg-stage-topline">
                <h4 class="cg-stage-title">Feed Output</h4>
                <span class="cg-stage-badge" style="background: rgba(71, 85, 105, 0.12); color: #334155;">Main app workflow</span>
              </div>
              <div class="cg-stage-copy">The feed path ends as the live operator dashboard: shortlist, move map, and Mr. Know It All's quick justification.</div>
              <div class="cg-flow-row" id="__ID__-feed-output-lane"></div>
            </section>
          </div>
        </div>
        <div class="cg-panel">
          <div class="cg-panel-kicker">Selected layer</div>
          <h4 id="__ID__-title">Plan Optimizer</h4>
          <div class="cg-panel-subtitle" id="__ID__-subtitle">Natural plan size</div>
          <div class="cg-panel-tag" id="__ID__-tag"></div>

          <div class="cg-section">
            <div class="cg-section-title">What it does</div>
            <div class="cg-section-body" id="__ID__-summary"></div>
          </div>
          <div class="cg-section">
            <div class="cg-section-title">Code owner</div>
            <div class="cg-section-body" id="__ID__-file"></div>
          </div>
          <div class="cg-section">
            <div class="cg-section-title">Inputs</div>
            <div class="cg-section-body" id="__ID__-inputs"></div>
          </div>
          <div class="cg-section">
            <div class="cg-section-title">Outputs</div>
            <div class="cg-section-body" id="__ID__-outputs"></div>
          </div>
          <div class="cg-section">
            <div class="cg-section-title">Math / logic</div>
            <div class="cg-section-body" id="__ID__-math"></div>
          </div>

          <div class="cg-caption">The shared core in the middle is where the backend does most of the real work: live context, forecasting, graph candidate generation, scoring, and optimization. The prompt path and feed path are just two different ways of entering that core.</div>
        </div>
      </div>

      <div class="cg-mini-note">
        <div class="cg-mini-card"><strong>Live traffic right now</strong><span>__TRAFFIC__</span></div>
        <div class="cg-mini-card"><strong>Forecast window</strong><span>__WINDOW__ using __MODEL__</span></div>
        <div class="cg-mini-card"><strong>Why this visual changed</strong><span>The first version felt too merged and too hover-heavy. This one splits the two entry paths clearly and keeps interaction click-only so it stays fast.</span></div>
      </div>
      <script>
        const nodes = __NODES__;
        const root = document.getElementById("__ID__");
        const colorMap = {
          entry: "#f59e0b",
          feed: "#14b8a6",
          data: "#2563eb",
          forecast: "#d97706",
          graph: "#10b981",
          planning: "#ef4444",
          llm: "#7c3aed",
          memory: "#475569"
        };
        const nodeById = new Map(nodes.map((d) => [d.id, d]));
        const filterSets = {
          all: new Set(nodes.map((d) => d.id)),
          prompt: new Set(["prompt", "intent", "context", "forecast", "graph", "scoring", "optimizer", "explain", "trace"]),
          feed: new Set(["feed", "feedlogic", "context", "forecast", "graph", "scoring", "optimizer", "feedui"]),
          core: new Set(["context", "forecast", "graph", "scoring", "optimizer"])
        };

        const lanes = {
          "__ID__-prompt-lane": ["prompt", "intent"],
          "__ID__-core-lane": ["context", "forecast", "graph", "scoring", "optimizer"],
          "__ID__-prompt-output-lane": ["explain", "trace"],
          "__ID__-feed-lane": ["feed", "feedlogic"],
          "__ID__-feed-output-lane": ["feedai", "feedui"]
        };

        function buildNode(nodeId) {
          const node = nodeById.get(nodeId);
          const button = document.createElement("button");
          button.type = "button";
          button.className = "cg-node-btn";
          button.dataset.id = node.id;
          button.dataset.group = node.group;
          button.innerHTML = `
            <span class="cg-node-title">${node.title}</span>
            <span class="cg-node-subtitle">${node.subtitle}</span>
          `;
          button.addEventListener("click", () => focusNode(node.id));
          return button;
        }

        function buildArrow(symbol) {
          const arrow = document.createElement("div");
          arrow.className = "cg-arrow";
          arrow.textContent = symbol;
          return arrow;
        }

        function renderLanes() {
          Object.entries(lanes).forEach(([containerId, nodeIds]) => {
            const container = root.querySelector(`#${containerId}`);
            if (!container) return;
            const isCore = containerId.includes("core");
            nodeIds.forEach((nodeId, index) => {
              container.appendChild(buildNode(nodeId));
              if (index < nodeIds.length - 1) {
                container.appendChild(buildArrow(isCore ? "↓" : "→"));
              }
            });
          });
        }

        const titleEl = root.querySelector("#__ID__-title");
        const subtitleEl = root.querySelector("#__ID__-subtitle");
        const tagEl = root.querySelector("#__ID__-tag");
        const summaryEl = root.querySelector("#__ID__-summary");
        const fileEl = root.querySelector("#__ID__-file");
        const inputsEl = root.querySelector("#__ID__-inputs");
        const outputsEl = root.querySelector("#__ID__-outputs");
        const mathEl = root.querySelector("#__ID__-math");
        const nodeButtons = [];

        function tagStyles(group) {
          const color = colorMap[group];
          return {
            background: color + "1f",
            color
          };
        }

        function focusNode(nodeId) {
          const active = nodeById.get(nodeId);
          if (!active) return;
          nodeButtons.forEach((button) => {
            button.classList.toggle("is-active", button.dataset.id === nodeId);
          });

          titleEl.textContent = active.title;
          subtitleEl.textContent = active.subtitle;
          summaryEl.textContent = active.summary;
          fileEl.textContent = active.file;
          inputsEl.textContent = active.inputs;
          outputsEl.textContent = active.outputs;
          mathEl.textContent = active.math;
          tagEl.textContent = active.group.toUpperCase();
          const styles = tagStyles(active.group);
          tagEl.style.background = styles.background;
          tagEl.style.color = styles.color;
        }

        function applyFilter(filterName) {
          const visible = filterSets[filterName] || filterSets.all;
          nodeButtons.forEach((button) => {
            button.classList.toggle("is-muted", !visible.has(button.dataset.id));
          });
          root.querySelectorAll(".cg-stage-card").forEach((section) => {
            const sectionName = section.dataset.section;
            const shouldMute =
              filterName === "prompt" ? sectionName === "feed" :
              filterName === "feed" ? sectionName === "prompt" :
              filterName === "core" ? sectionName !== "core" :
              false;
            section.classList.toggle("is-muted", shouldMute);
          });
        }

        renderLanes();
        root.querySelectorAll(".cg-node-btn").forEach((button) => nodeButtons.push(button));

        root.querySelectorAll(".cg-filter").forEach((button) => {
          button.addEventListener("click", () => {
            root.querySelectorAll(".cg-filter").forEach((el) => el.classList.remove("active"));
            button.classList.add("active");
            applyFilter(button.dataset.filter);
            if (button.dataset.filter === "prompt") {
                focusNode("intent");
            } else if (button.dataset.filter === "feed") {
                focusNode("feedlogic");
            } else if (button.dataset.filter === "core") {
              focusNode("optimizer");
            } else {
              focusNode("optimizer");
            }
          });
        });

        applyFilter("all");
        focusNode("optimizer");
      </script>
    </div>
    """
    component_html = (
        component_html.replace("__ID__", component_id)
        .replace("__NODES__", json.dumps(nodes))
        .replace("__TRAFFIC__", html.escape(traffic_summary))
        .replace("__WINDOW__", html.escape(forecast_window))
        .replace("__MODEL__", html.escape(demand_model))
    )
    components.html(component_html, height=960, scrolling=False)


def render_result(result: Dict[str, Any], snapshot: Dict[str, Any]):
    st.markdown(
        """
        <div class="decision-box">
            <h2>{decision}</h2>
            <p><strong>Confidence:</strong> {confidence}</p>
            <p><strong>Decision ID:</strong> <code>{decision_id}</code></p>
        </div>
        """.format(
            decision=format_decision_label(result.get("decision")),
            confidence=prettify_number(result.get("confidence")),
            decision_id=result.get("decision_id", "N/A"),
        ),
        unsafe_allow_html=True,
    )

    tab_a, tab_b, tab_c = st.tabs(["Recommendation", "Why This Move", "Neo4j Trace"])

    with tab_a:
        st.subheader("Recommended Plan Summary")
        st.write(result.get("reasoning", "No reasoning was returned."))
        parse_status = result.get("intent_parse_status", "unknown")
        parse_status_label = "LLM intent parse" if parse_status == "llm_success" else "Heuristic fallback"
        st.caption(
            "Interpretation status: {status} | Request type: {request_type} | Plan selection mode: {mode}".format(
                status=parse_status_label,
                request_type=str(result.get("request_type", "unknown")).replace("_", " ").title(),
                mode=str(result.get("plan_selection_mode", "unknown")).replace("_", " ").title(),
            )
        )
        move_plan_steps = result.get("move_plan_steps") or []
        if result.get("plan_summary"):
            st.caption(result.get("plan_summary"))
        optimization_summary = result.get("optimization_summary") or {}
        if optimization_summary:
            st.markdown("#### Optimization Summary")
            opt_cols = st.columns(4)
            opt_cols[0].metric("Selected Steps", optimization_summary.get("selected_step_count", 0))
            opt_cols[1].metric("Objective Value", prettify_number(optimization_summary.get("objective_value")))
            opt_cols[2].metric(
                "Marginal Next Move",
                prettify_number(optimization_summary.get("marginal_value_of_next_move")),
            )
            opt_cols[3].metric(
                "Plan Type",
                "Monitor" if not move_plan_steps else ("Multi-Move" if len(move_plan_steps) > 1 else "Single Move"),
            )
            with st.container(border=True):
                st.markdown("**Why this plan size was chosen**")
                st.write(
                    optimization_summary.get("reason_plan_size_was_optimal")
                    or "No optimizer rationale was returned."
                )
                binding = optimization_summary.get("binding_constraints") or []
                if binding:
                    st.caption("Binding constraints: " + ", ".join(binding))
                stopping = optimization_summary.get("stopping_factors") or []
                if stopping:
                    st.caption("Stopping factors: " + ", ".join(stopping))
                next_best = optimization_summary.get("next_best_rejected_move") or {}
                if next_best:
                    st.caption(
                        "Best unselected next move: {source} -> {target} | adjusted value {value}".format(
                            source=next_best.get("source_station") or "Unknown source",
                            target=next_best.get("target_station") or "Unknown target",
                            value=prettify_number(next_best.get("plan_adjusted_score")),
                        )
                    )
        if move_plan_steps:
            plan_cols = st.columns(5)
            plan_cols[0].metric("Plan Type", "Multi-Move" if len(move_plan_steps) > 1 else "Single Move")
            plan_cols[1].metric("Plan Steps", result.get("plan_step_count", len(move_plan_steps)))
            plan_cols[2].metric("Total Bikes", prettify_number(result.get("plan_total_bikes")))
            plan_cols[3].metric("Total Distance", prettify_number(result.get("plan_total_distance_miles"), " mi"))
            plan_cols[4].metric("Target Stations", prettify_number(result.get("plan_distinct_target_count")))
            if len(move_plan_steps) > 1:
                plan_rows = []
                for step in move_plan_steps:
                    plan_rows.append(
                        {
                            "Step": step.get("step_number"),
                            "Action": format_decision_label(step.get("recommended_action")),
                            "Source": step.get("source_station"),
                            "Target": step.get("target_station"),
                            "Bikes": step.get("bikes_to_move"),
                            "Distance (mi)": step.get("travel_distance_miles"),
                            "Travel (min)": step.get("travel_time_minutes"),
                            "Plan Score": step.get("plan_adjusted_score"),
                        }
                    )
                st.markdown("#### Coordinated Plan Steps")
                st.dataframe(pd.DataFrame(plan_rows), use_container_width=True, hide_index=True)

        detail_rows = [
            [
                ("Primary Action", format_decision_label(result.get("recommended_action"))),
                ("Target Station", result.get("target_station") or "N/A"),
                ("Travel Distance", prettify_number(result.get("travel_distance_miles"), " mi")),
            ],
            [
                ("Source Station", result.get("source_station") or "N/A"),
                ("Target Zone", result.get("target_zone") or "N/A"),
                ("Travel Time", prettify_number(result.get("travel_time_minutes"), " min")),
            ],
            [
                ("Source Zone", result.get("source_zone") or "N/A"),
                ("Bikes To Move", prettify_number(result.get("bikes_to_move"))),
                ("Traffic Delay", prettify_number(result.get("traffic_delay_minutes"), " min")),
            ],
            [
                (
                    "Move Limit",
                    prettify_number(result.get("move_size_limit_bikes"), " bikes")
                    if result.get("move_size_limit_bikes") is not None
                    else "No explicit limit",
                ),
                ("Forecast Window", forecast_window_label(result.get("time_context") or {}).title()),
                ("Weather", result.get("weather_summary") or "N/A"),
            ],
        ]
        for row in detail_rows:
            cols = st.columns(3)
            for col, (label, value) in zip(cols, row):
                with col:
                    render_detail_card(label, value)

        context_col1, context_col2 = st.columns(2)
        with context_col1:
            if result.get("move_size_limit_bikes") is not None:
                st.caption(
                    "Prompt constraint: this recommendation stays within the operator-specified limit of {capacity} bikes.".format(
                        capacity=result.get("move_size_limit_bikes") or 0,
                    )
                )
            else:
                st.caption("No move-size limit was specified in the request.")
        with context_col2:
            st.caption("Traffic: " + (result.get("traffic_summary") or "N/A"))

        st.markdown("#### Time-Aware Demand Check")
        demand_col1, demand_col2 = st.columns(2)
        with demand_col1:
            time_context = result.get("time_context") or {}
            st.write(
                "Local time: {time} | {weekday} | {peak}".format(
                    time=format_new_york_time(time_context.get("local_timestamp")),
                    weekday=time_context.get("weekday_name", "unknown day"),
                    peak=str(time_context.get("peak_label", "unknown")).replace("_", " ").title(),
                )
            )
            st.caption(
                "Demand model: {name} | Data source: {source} | Active forecast window: {window}".format(
                    name=result.get("demand_model_display_name", "Unknown demand model"),
                    source=result.get("demand_profile_source", "starter profile"),
                    window=forecast_window_label(time_context),
                )
            )
        with demand_col2:
            st.write(result.get("target_forecast_summary") or "No target-side demand forecast summary is available.")
            if result.get("source_forecast_summary"):
                st.caption("Source safeguard: " + str(result["source_forecast_summary"]))

        st.markdown("#### Parsed Request Intent")
        with st.container(border=True):
            render_intent_summary(result.get("intent_profile") or {})

        st.markdown("#### Ranked Alternatives")
        candidates = result.get("candidate_moves") or []
        if candidates:
            horizon_label = forecast_window_label(time_context)
            ranked_candidates = []
            for idx, move in enumerate(
                sorted(candidates, key=lambda item: item.get("benefit_score", 0), reverse=True),
                start=1,
            ):
                ranked_candidates.append(
                    {
                        "Rank": idx,
                        "Action": format_decision_label(move.get("recommended_action")),
                        "Source": move.get("source_station"),
                        "Source Zone": move.get("source_zone"),
                        "Target": move.get("target_station"),
                        "Target Zone": move.get("target_zone"),
                        "Bikes": move.get("bikes_to_move"),
                        "In Plan": "Yes" if move.get("selected_for_plan") else "",
                        "Move Limit": move.get("move_size_limit_bikes"),
                        "Distance (mi)": move.get("travel_distance_miles"),
                        "Travel (min)": move.get("travel_time_minutes"),
                        "Traffic Delay": move.get("traffic_delay_minutes", 0),
                        f"Target {horizon_label} Shortage": move.get("target_projected_bike_shortage", 0),
                        f"Source {horizon_label} Risk": move.get("source_projected_bike_shortage", 0),
                        "Target Flow": str(move.get("target_historical_direction", "unknown")).title(),
                        "Score": move.get("benefit_score"),
                    }
                )
            st.dataframe(pd.DataFrame(ranked_candidates), use_container_width=True, hide_index=True)
        else:
            st.info("No alternative moves were returned.")

        st.markdown("#### Move Visuals")
        st.markdown("##### Recommended Corridors")
        render_move_map(result, snapshot)

        insight_col1, insight_col2 = st.columns([1.15, 0.85], gap="large")
        with insight_col1:
            with st.container(border=True):
                render_demand_outlook(result)
        with insight_col2:
            with st.container(border=True):
                render_score_breakdown(result)

        st.markdown("#### Raw Context Snapshot")
        live = result.get("live_snapshot_excerpt") or {}
        st.json(live)

    with tab_b:
        st.subheader("Rules Used")
        rules = result.get("rules_details") or []
        if rules:
            for idx, rule in enumerate(rules, start=1):
                with st.container(border=True):
                    st.markdown(f"**{idx}. {rule.get('name', 'Unknown Rule')}**")
                    st.write(rule.get("description", "No description available."))
                    if rule.get("activation_reason"):
                        st.caption("Why it fired: " + str(rule.get("activation_reason")))
                    st.caption("Tags: " + ", ".join(rule.get("tags", [])))
        else:
            st.info("No rules were returned for this decision.")

        st.subheader("Comparable Past Decisions")
        precedents = result.get("precedents_details") or []
        if precedents:
            for idx, case in enumerate(precedents, start=1):
                with st.container(border=True):
                    st.markdown(
                        "**{idx}. {decision}**  \nSimilarity: {similarity}".format(
                            idx=idx,
                            decision=format_decision_label(case.get("decision")),
                            similarity=prettify_number(case.get("similarity")),
                        )
                    )
                    st.write(case.get("prompt", "No prompt available."))
                    st.caption(case.get("reasoning", ""))
        else:
            st.info("No comparable decisions were found yet.")

    with tab_c:
        decision_id = result.get("decision_id")
        st.caption(
            "Use this query in Neo4j Browser to inspect the saved decision, parsed intent, optimizer trace, coordinated plan, candidate moves, stations, zones, "
            "rules, weather, traffic, and forecast context together. The schema is stable by design; what should vary between runs are the connected stations, "
            "plan steps, traffic events, constraints, and intent details."
        )
        st.markdown(f"[Open Neo4j Browser]({NEO4J_BROWSER_URL})")
        if decision_id:
            st.code(build_trace_query(decision_id), language="cypher")
        else:
            st.info("No decision ID available.")


def render_about_section(traffic: Dict[str, Any], demand: Dict[str, Any]):
    traffic_status = "Live 511NY traffic events" if traffic.get("enabled") else "Traffic layer currently disabled"
    traffic_note = (
        traffic.get("summary")
        or "The app falls back to bike-share demand, distance, and weather when traffic is unavailable."
    )
    demand_note = (
        "The system uses a LightGBM forecasting layer trained on hourly Citi Bike trip-history profiles. "
        "It predicts zone-level demand first, then adjusts that signal to each individual station using live station conditions."
    )
    time_context = demand.get("time_context") or {}

    st.subheader("1. Project At A Glance")
    st.markdown(
        """
        This repository is a **bike-share rebalancing decision support system** for Citi Bike NYC.

        The main idea is simple:

        - pull the live network state
        - forecast where pressure is likely to build next
        - use Neo4j to organize the current operating context
        - score and optimize the best rebalance moves
        - explain the result in plain language

        The main Streamlit workflow is now the **Recommended Moves** feed. The backend also keeps an optional prompt-driven `/decide` route for experiments and full trace capture, but the professor-facing app experience is meant to read as a live operations dashboard rather than a chatbot.
        """
    )

    st.subheader("2. How To Run This Project")
    st.markdown(
        """
        Use the commands below from the project root:

        ```bash
        python3 -m venv .venv
        source .venv/bin/activate
        pip install -r requirements.txt
        cp .env.example .env
        PYTHONPATH=. .venv/bin/python scripts/test_neo4j.py
        PYTHONPATH=. .venv/bin/python scripts/load_knowledge_base.py
        PYTHONPATH=. .venv/bin/python scripts/enrich_knowledge_base.py
        uvicorn app:app --host 127.0.0.1 --port 8000
        streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
        ```

        Then open:

        - `http://127.0.0.1:8501` for the Streamlit app
        - `http://127.0.0.1:8000/docs` for the FastAPI docs

        Required environment values live in `.env.example`, especially:

        - Neo4j credentials
        - local Ollama/Qwen settings
        - optional 511NY traffic key
        """
    )

    st.subheader("3. Folder Structure")
    st.markdown(
        """
        The most important project files are:

        ```text
        context-graphs/
        ├── app.py                         FastAPI entrypoint
        ├── streamlit_app.py               Streamlit UI
        ├── README.md                      project guide
        ├── Config/
        │   ├── llm.py                     local Qwen/Ollama configuration
        │   └── neo4j.py                   Neo4j connection helpers
        ├── services/
        │   ├── orchestration.py           end-to-end planning + optimization
        │   ├── demand_model.py            LightGBM forecasting
        │   ├── graph.py                   Neo4j sync and trace logic
        │   └── mobility_data.py           Citi Bike, weather, and traffic ingestion
        ├── scripts/
        │   ├── load_knowledge_base.py     seed rules
        │   ├── enrich_knowledge_base.py   seed zones, depots, precedents
        │   ├── build_demand_profiles.py   rebuild demand profiles
        │   ├── train_demand_model.py      retrain LightGBM
        │   ├── test_neo4j.py              connectivity check
        │   └── smoke_decision.py          graph read/write smoke test
        ├── data/
        │   └── citibike_demand_profiles.json
        └── models/
            └── citibike_demand_lgbm.joblib
        ```
        """
    )

    st.subheader("4. How To Reproduce Figures And Results")
    st.markdown(
        """
        This project uses **live external feeds**, so exact station names, rankings, and traffic counts will change over time. What is reproducible is the workflow, figure types, and decision pipeline.

        To reproduce the main outputs:

        1. **Live network figure**
           Open `Control Room` and inspect `Live Network Map`.

        2. **Live recommendation figure**
           Open `Recommended Moves` and inspect:
           - `Current Highest-Value Plan`
           - `Worthwhile Live Move Opportunities`
           - `Mr. Know It All`
           - `Live Move Map`

        3. **Neo4j trace figure**
           Use the optional backend prompt route once:

           ```bash
           curl -s -X POST http://127.0.0.1:8000/decide \
             -H "Content-Type: application/json" \
             -d '{"request":"Look over the system and tell me where we should focus right now.","evidence":[],"actor":"mobility_planner_ui"}'
           ```

           Then open `Decision History`, expand the newest decision, copy the generated Cypher query, and run it in Neo4j Browser.

        4. **Forecast/model reproduction**
           Rebuild demand profiles with `scripts/build_demand_profiles.py` and retrain the model with `scripts/train_demand_model.py`.
        """
    )

    st.subheader("5. Main User Workflow")
    st.markdown(
        """
        A typical professor or operator walkthrough looks like this:

        1. Start in `Control Room` to inspect the live city snapshot.
        2. Move to `Recommended Moves` to see the current highest-value plan and the broader shortlist.
        3. Read Mr. Know It All's explanation to understand why the optimizer stopped where it did.
        4. Open `Decision History` if you want to inspect stored graph traces.
        5. Use the optional `/decide` API path only when you want a one-off prompted experiment and a full persisted trace.
        """
    )

    st.subheader("6. System Diagram")
    st.markdown(
        """
        The diagram below shows the application as **two execution paths** that merge into one shared planning core.

        - the **main app path** is the hourly Recommended Moves feed
        - the **optional backend path** is the prompted `/decide` route used for experiments and full trace capture

        Both share the same live context, forecasting, graph query, scoring, and optimization layers. The feed ends in a lightweight Qwen side-panel explanation, while the optional prompt path continues into the fuller explanation and persisted trace branch.
        """
    )
    render_system_diagram(traffic, demand)

    st.subheader("7. End-To-End System Flow")
    st.markdown(
        """
        The application has **two entry paths** that share one planning core.

        **A. Main feed path (`GET /recommended-moves`)**

        1. The app asks the backend for the current worthwhile move opportunities.
        2. This path skips free-form prompt parsing and starts from a built-in network-assessment request.

        **B. Optional prompt path (`POST /decide`)**

        3. The backend can also accept a natural-language request for experiments or report-style trace capture.
        4. A first LLM call parses that request into structured intent JSON.

        **C. Shared planning core**

        5. The orchestration layer builds the live operating context from Citi Bike, weather, traffic, and the current New York time window.
        6. The forecasting layer computes zone-level demand, then adjusts it to each station.
        7. The live state, forecasts, and request context are projected into Neo4j.
        8. Neo4j generates graph-derived source-target candidate pairs.
        9. Python scores those candidates using shortage severity, source protection, distance, traffic, weather, and the request priorities.
        10. A mixed-integer optimizer chooses whether the best response is monitor, one move, or a coordinated plan.

        **D. Output branches**

        11. The feed path renders the shortlist, move map, and Mr. Know It All's Qwen summary.
        12. The optional prompt path uses a fuller explanation branch and writes a richer decision trace back into Neo4j.
        """
    )

    with st.expander("8. Layer 1: Operator Interface", expanded=True):
        st.markdown(
            """
            Streamlit is the operator-facing layer.

            It does three jobs:

            - shows the live network map and station tables
            - supports the **Control Room** live overview and the **Recommended Moves** live-feed workflow
            - renders the current best plan, ranked alternatives, forecast summaries, and Mr. Know It All's side-panel explanation on the Recommended Moves tab

            This is the layer a non-technical user interacts with, but it is only the front door to the deeper system.
            """
        )

    with st.expander("9. Layer 2: Intent Parsing Layer", expanded=True):
        st.markdown(
            """
            The first LLM call is now an **intent parser**, not the final decision engine.

            Its job is to read the natural-language request and convert it into structured planning intent such as:

            - single move vs coordinated plan
            - preferred number of plan steps
            - whether ranked alternatives are required
            - hard constraints like move-size limits
            - soft priorities like projected shortage vs distance sensitivity
            - any explicit zone or station focus

            That structured intent is then passed into the deterministic planning layer. This makes the interface feel more natural in conversation, while keeping the operational decision logic readable and auditable.

            If the intent parser does not return usable JSON quickly enough, the backend falls back to a conservative heuristic parser so the recommendation flow still completes.

            Important: this layer belongs to the backend **prompt path only**. The main Streamlit workflow does not depend on it because the Recommended Moves feed starts from a built-in network-assessment request.
            """
        )

    with st.expander("10. Layer 3: Live Data Ingestion", expanded=True):
        st.markdown(
            """
            The ingestion layer pulls the real-world context that **both entry flows** depend on:

            - **Live Citi Bike GBFS data**
              Station locations, available bikes, open docks, station capacity, and service status.
            - **National Weather Service data**
              Weather alerts and disruption signals that can change urgency or rider behavior.
            - **511NY traffic data** when configured
              Corridor friction for rebalance moves.
            - **Clock / calendar context**
              The current New York local time, weekday/weekend status, and the active forecast window.
            - **Operator-supplied move constraints**
              The app does not hardcode a fleet model. If the planner writes a loading or move-size cap directly into the prompt or evidence, such as `up to 4 bikes` or `max 6 bikes`, the scoring layer will respect that limit.

            Current traffic status: **{traffic_status}**

            {traffic_note}

            Current demand window: **{weekday} / {peak}**

            {demand_note}
            """.format(
                traffic_status=traffic_status,
                traffic_note=traffic_note,
                weekday=time_context.get("weekday_name", "Unknown day"),
                peak=str(time_context.get("peak_label", "unknown")).replace("_", " "),
                demand_note=demand_note,
            )
        )

    with st.expander("11. Layer 4: ML Forecasting Layer", expanded=True):
        st.markdown(
            """
            The forecasting layer is intentionally split into two parts:

            - **Zone model**
              A LightGBM regressor pair predicts pickup and return intensity for each operating zone using:
              - zone
              - hour of day
              - weekday/weekend
              - peak-window indicators
            - **Station adjustment**
              The zone forecast is then adapted to each station using:
              - station capacity relative to the zone average
              - reliability score
              - the live bike/dock state at that station

            This is why the app can still make station-specific decisions even though the ML model itself is trained at the zone level.

            The forecast window is also adaptive:

            - during normal periods, the decision layer uses the standard short-horizon window
            - during low-demand overnight periods, the system expands that window so the forecast looks farther ahead instead of overreacting to a quiet 90-minute slice
            """
        )

    with st.expander("12. Layer 5: Neo4j Context Graph", expanded=True):
        st.markdown(
            """
            Neo4j is not only the system's memory layer anymore. It is also part of the **working decision loop**.

            It becomes a context graph because it stores:
            - the live operational state
            - the parsed operator intent
            - the relationships between stations and zones
            - the current forecast context
            - the rules that matter to the move
            - the ranked alternatives
            - the selected coordinated plan steps
            - the final decision trace

            In this project, the graph stores:

            - **Decision** nodes for each recommendation
            - **Actor** nodes for the user or system making the request
            - **OperationalRule** nodes for the planning rules that were followed
            - **NetworkSnapshot** nodes for the live system state used at decision time
            - **WeatherSnapshot** nodes for weather conditions
            - **TrafficSnapshot** and **TrafficEvent** nodes when traffic is available
            - **TimeContext** nodes for the local demand window
            - **IntentProfile**, **PriorityProfile**, and **ScenarioConstraint** nodes for the parsed operator request
            - **DemandForecast** nodes for the source and target forecast state
            - **MoveOption** nodes for ranked alternatives
            - **MovePlan** and **PlanStep** nodes for the selected coordinated plan
            - **Station** and **Zone** nodes for the physical operating network
            - **Evidence** nodes for user-provided context

            Important relationships include:

            - `Actor -> MADE -> Decision`
            - `Decision -> FOLLOWS -> OperationalRule`
            - `Decision -> USED_SNAPSHOT -> NetworkSnapshot`
            - `Decision -> CONSIDERED_TRAFFIC -> TrafficSnapshot`
            - `Decision -> CONSIDERED_AT -> TimeContext`
            - `Decision -> BASED_ON_INTENT -> IntentProfile`
            - `IntentProfile -> PRIORITIZES -> PriorityProfile`
            - `IntentProfile -> CONSTRAINED_BY -> ScenarioConstraint`
            - `Decision -> CONSIDERED_FORECAST -> DemandForecast`
            - `Decision -> CONSIDERED -> MoveOption`
            - `Decision -> RECOMMENDS_PLAN -> MovePlan`
            - `MovePlan -> CONTAINS_STEP -> PlanStep`
            - `MoveOption -> FROM / TO -> Station`
            - `PlanStep -> FROM / TO -> Station`
            - `Station -> IN_ZONE -> Zone`

            The graph therefore acts as all three:

            - a **working context layer** for the current live system state
            - a **trace store** for prompt-driven decisions
            - a **memory system** for future retrieval of comparable decisions

            In the current build, the graph is used in two directions:

            1. **Before the decision**
               The backend syncs the live station state, parsed intent or feed request context, time context, and forecasts into Neo4j, then queries the graph to assemble candidate source-target move pairs.

            2. **After the decision**
               The prompt path writes the selected decision, move options, rules, parsed intent, and context back into Neo4j so the trace can be inspected and reused later. The Recommended Moves feed reuses the shared graph context but is not intended to create a full user-style trace every time the timer refreshes.

            One important detail: the **schema** of the trace is intentionally stable, so some node types will appear in many decisions. That is normal. What should vary between runs is:

            - which stations appear
            - which rules actually fire
            - which forecasts and plan steps get attached
            - whether the parsed intent asks for a single move or a coordinated plan

            In other words, the graph should feel like the same readable blueprint applied to different live situations, not like a completely different schema every time.

            At the moment, similar-decision retrieval is based on lexical and structured similarity over stored decision fields rather than a full vector-embedding pipeline. That is a deliberate simplification for the prototype.
            """
        )

    with st.expander("13. Layer 6: Candidate Generation + Decision Scoring", expanded=True):
        st.markdown(
            """
            Once the live state and station forecasts are in Neo4j, the shared planning core becomes graph-first:

            1. **Cypher queries Neo4j**
               It finds stressed target stations, plausible donor stations, and source-target relationships grounded in the live graph.
            2. **The request context tunes the deterministic layer**
               On the prompt path, the structured intent from the first LLM call can adjust plan size, scoring weights, source-reuse behavior, same-zone preference, and practical-distance sensitivity. On the feed path, the built-in network-assessment request supplies those defaults automatically.
            3. **Python scores the graph-derived candidates**
               Each move is ranked using:
               - live shortage severity
               - projected shortage over the active forecast window
               - source protection
               - parsed intent priorities and constraints
               - optional move-size constraints stated in the prompt or evidence
               - distance and travel time
               - weather
               - optional traffic delay
               - active operating rules
            4. **An optimization planner selects the move portfolio**
               The planner evaluates the ranked candidates as a portfolio problem. It can return zero, one, or several compatible moves, and the final plan size emerges from the objective and constraints instead of being hardcoded.
            5. **The UI shows the plan plus the underlying candidates**
               This keeps the system inspectable instead of hiding the coordinated plan behind one opaque output.

            This keeps the graph central to the decision instead of using Neo4j only as an after-the-fact logging store.
            """
        )

    st.subheader("14. Layer 7: LangChain + LLM Layers")
    st.markdown(
        """
        The app uses **LangChain** differently depending on which entry flow is active:

        1. **Intent parsing at the start of the prompt path**
           LangChain asks the local LLM to convert the planner's natural-language request into structured intent JSON.
           If that parser call fails or times out, the app falls back to a heuristic intent profile so the rest of the pipeline still runs.

        2. **Explanation at the end of the prompt path**
           LangChain packages the parsed intent, the top graph-derived candidates, the selected plan, the active rules that fired, the live context, and comparable prior decisions into a prompt for the final explanation call.

        3. **A lighter LLM breakdown on the feed path**
           The Recommended Moves tab now uses the same local Qwen model to produce a short side-panel briefing from Mr. Know It All. This is lighter than the full prompted-decision response and is grounded in the already-selected live plan.

        In practical terms:

        - Neo4j and the scoring logic decide which moves are plausible
        - the first LLM call parses the request into structured planning intent when the user asked a question
        - the deterministic middle layer uses either parsed intent or feed defaults to influence retrieval, scoring, and optimization
        - an optimization planner selects the final move set and natural plan size
        - the prompt path uses a fuller explanation branch for complete decision responses
        - the Recommended Moves feed uses a shorter Qwen breakdown to justify the live shortlist on the side

        This means the LLM is used for **natural-language interpretation and explanation**, not as the sole operational decision engine.

        The project also includes a deterministic fallback path. If the local model is slow or does not return usable JSON, the app still produces a recommendation from the structured scoring layer.
        """
    )

    with st.expander("15. Layer 8: Memory, Trace, And Comparable Cases", expanded=True):
        st.markdown(
            """
            After a recommendation is made, the system writes the full decision trace back into Neo4j.

            That sentence applies mainly to the **prompt-driven decision flow**. The Recommended Moves feed is designed more like a live operational dashboard, so it uses the shared graph context and planner but does not need to create the same full user-facing trace object on every refresh.

            That stored memory includes:

            - the final decision
            - the parsed intent that framed the decision
            - the selected coordinated plan and each plan step
            - source and target stations
            - move options that were considered
            - weather, traffic, and time context
            - station-level demand forecasts
            - the rules that actually fired
            - the actor who requested the recommendation

            Later requests can then retrieve comparable past decisions. This is what turns the project from a one-shot inference tool into a graph-backed decision memory system.
            """
        )

    with st.expander("16. How The Layers Interact", expanded=True):
        st.markdown(
            """
            The system works as **two entry paths wrapped around one shared planning stack**:

            - **Control Room prompts** enter through the natural-language path
            - **Recommended Moves refreshes** enter through the timed feed path
            - **Live data ingestion** keeps the operating picture current for both
            - **Intent parsing** translates natural-language requests into structured planning instructions when the prompt path is active
            - **LightGBM forecasting** estimates near-term demand by zone
            - **Station adjustment** converts that zone forecast into station-level risk
            - **Neo4j** stores and connects the live state, parsed intent, rules, stations, zones, and forecasts
            - **Cypher + Python scoring** turn that graph into ranked candidate moves while respecting either the parsed request or the feed defaults, plus any explicit move-size cap supplied by the operator
            - **An optimization planner** turns those ranked candidates into a move portfolio whose size emerges naturally from value, cost, and constraints
            - **LangChain + Ollama** parse intent on the backend prompt path and also generate Mr. Know It All's side-panel feed breakdown
            - **Neo4j write-back** stores prompt-driven traces for future retrieval, while the feed path remains a lightweight live operator surface

            That layered design is the main architectural idea of the project: each component has a specific job, and the recommendation emerges from their interaction instead of from a single opaque model call.
            """
        )

    with st.expander("17. Technology Stack", expanded=True):
        st.markdown(
            """
            The current build uses:

            - **Streamlit** for the decision cockpit and map-based UI
            - **FastAPI** for the backend API
            - **LangChain** for prompt orchestration with the local model
            - **Ollama** for local LLM inference
            - **Neo4j** for the context graph and decision memory
            - **Citi Bike GBFS** for live station data
            - **LightGBM demand forecasting** trained from Citi Bike trip-history-derived zone profiles
            - **National Weather Service API** for weather context
            - **511NY API** for traffic context when configured
            """
        )

    with st.expander("18. What This Project Is Good At"):
        st.markdown(
            """
            This project is strongest as a demo of:

            - graph-backed decision memory
            - graph-first candidate generation
            - LLM-based intent parsing into structured planning inputs
            - ML forecasting plus station-level adjustment
            - coordinated multi-move planning from ranked candidates
            - explainable AI recommendations
            - layered live context
            - mobility operations reasoning
            - human-readable decision traces

            It is designed to make sense both to non-technical viewers and to people who want to inspect the implementation details.
            """
        )

    with st.expander("19. Current Limitations And Next Steps", expanded=True):
        st.markdown(
            """
            This is still a prototype, so a few things are intentionally lightweight:

            - The optimizer is still a compact prototype planner rather than a full dispatch-grade fleet optimizer with exact road routing.
            - The LightGBM forecaster is trained on zone-level historical demand profiles, then adapted to each station. That is stronger than a simple baseline, but it is still lighter-weight than a full station-native model trained directly on raw trip events.
            - The first LLM call parses intent well enough for a prototype, but it is still schema-constrained and intentionally conservative rather than fully open-ended.
            - Vehicle or loading constraints are only enforced when the operator states them explicitly in the prompt or evidence. The system still does not solve full fleet routing or route sequencing.
            - Traffic is optional and only active once a 511NY developer key is configured.
            - Some recommendations may still fall back to deterministic reasoning if the local model is slow.
            - The UI is focused on clarity and demoability rather than dispatch-grade operations tooling.
            - Similar-decision retrieval is currently simpler than a full semantic retrieval stack.
            - Forecast quality can improve further by moving from zone-level modeling with station adjustment to a fully station-native forecasting model.

            Even with those limits, the core idea is already here:
            **live context in, structured recommendation out, full trace stored in the graph**.
            """
        )


overview = load_live_overview()
snapshot = overview.get("snapshot", {})
weather = overview.get("weather", {})
traffic = overview.get("traffic", {})
demand = overview.get("demand", {})
demand = ensure_zone_forecast_data(demand, snapshot, weather)

st.markdown(
    """
    <div class="hero">
        <h1>Bike Share Rebalancing Copilot</h1>
        <p>
            A context-aware decision support system for bike-share operations. It combines live network conditions,
            time-aware demand forecasting, operating rules, and graph-backed memory to recommend the next best rebalance move or small coordinated move plan.
        </p>
        <div class="chip-row">
            <span class="chip">LangChain + local Ollama</span>
            <span class="chip">Qwen "Mr. Know It All" breakdowns</span>
            <span class="chip">Neo4j context graph</span>
            <span class="chip">Live GBFS station feeds</span>
            <span class="chip">LightGBM demand forecasting</span>
            <span class="chip">Live NWS weather context</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

studio_tab, recommended_tab, history_tab, about_tab = st.tabs(
    ["Control Room", "Recommended Moves", "Decision History", "About"]
)

with studio_tab:
    summary = snapshot.get("summary", {})
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Stations in Snapshot", summary.get("station_count", 0))
    with col2:
        st.metric("Bikes Available", summary.get("total_bikes_available", 0))
    with col3:
        st.metric("Open Docks", summary.get("total_docks_available", 0))
    with col4:
        st.metric("Weather Alerts", weather.get("alert_count", 0))
    with col5:
        st.metric(
            "Current Demand Window",
            str((demand.get("time_context") or {}).get("peak_label", "unknown")).replace("_", " ").title(),
        )

    with st.container(border=True):
        st.markdown("**Current Network Context**")
        st.write(
            "System: {system} | Snapshot mode: {mode} | Snapshot time (New York): {time}".format(
                system=snapshot.get("system_name", "Unknown"),
                mode=snapshot.get("data_mode", "unknown"),
                time=format_new_york_time(snapshot.get("snapshot_at")),
            )
        )
        st.write(
            "Weather: {headline} | Disruption level: {level}".format(
                headline=weather.get("headline", "Unknown"),
                level=weather.get("disruption_level", "unknown"),
            )
        )
        st.write(
            "Traffic: {summary}".format(
                summary=traffic.get("summary", "Traffic layer unavailable"),
            )
        )
        st.write(
            "Forecast engine: {source} | Current New York time: {time} | {weekday}".format(
                source=demand.get("model_display_name", demand.get("profile_source", "starter profile")),
                time=current_new_york_time_label(),
                weekday=(demand.get("time_context") or {}).get("weekday_name", "unknown"),
            )
        )

    selected_station_names = get_selected_station_names(snapshot)
    st.subheader("Live Network Map")
    active_filter = render_map_legend(snapshot)
    if selected_station_names:
        control_col1, control_col2 = st.columns([0.78, 0.22])
        with control_col1:
            st.caption("Focused stations: " + ", ".join(selected_station_names))
        with control_col2:
            if st.button("Clear station focus", use_container_width=True):
                for key in ("at_risk_table", "surplus_table"):
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
    render_network_map(
        snapshot,
        filter_key=active_filter,
        selected_station_names=selected_station_names,
    )
    with st.container(border=True):
        render_zone_forecast_strip(demand)

    with st.container(border=True):
        st.markdown("**Operator workflow**")
        st.write(
            "Use this tab to read the live network state. Then switch to **Recommended Moves** to see the current shortlist and Mr. Know It All's Qwen-powered explanation of what is worth doing right now."
        )
        st.caption(
            "The conversational prompt box has been removed from the main workflow so the app behaves more like a live operations dashboard than a chat interface."
        )

    left, right = st.columns(2, gap="large")

    with left:
        render_station_table(
            "Most At-Risk Stations",
            snapshot.get("top_shortage_stations", []),
            "bike_deficit",
            "at_risk_table",
        )

    with right:
        render_station_table(
            "Largest Surplus Stations",
            snapshot.get("top_surplus_stations", []),
            "bike_surplus",
            "surplus_table",
        )

with recommended_tab:
    render_recommended_moves_tab(snapshot)

with history_tab:
    st.subheader("Recent Decisions From The Context Graph")
    try:
        recent = load_recent_decisions(limit=25)
        if not recent:
            st.info("No decisions have been written to the graph yet.")
        for decision in recent:
            preview = decision.get("prompt", "No prompt")
            preview = preview[:90] + "..." if len(preview) > 90 else preview
            with st.expander(f"{preview} | {format_decision_label(decision.get('decision'))}"):
                st.write(decision.get("reasoning", "No reasoning available."))
                cols = st.columns(5)
                cols[0].metric("Source", decision.get("source_station") or "N/A")
                cols[1].metric("Target", decision.get("target_station") or "N/A")
                cols[2].metric("Move", prettify_number(decision.get("bikes_to_move")))
                cols[3].metric("Travel", prettify_number(decision.get("travel_time_minutes"), " min"))
                cols[4].metric("Plan Steps", prettify_number(decision.get("plan_step_count")) or "1")
                if decision.get("id"):
                    st.code(build_trace_query(decision["id"]), language="cypher")
    except Exception as exc:
        st.error(f"Error loading graph history: {exc}")

with about_tab:
    render_about_section(traffic, demand)
