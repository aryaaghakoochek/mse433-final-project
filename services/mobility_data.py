import os
import time
from datetime import datetime, timezone
from math import atan2, cos, radians, sin, sqrt
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

GBFS_INFO_URL = os.getenv(
    "BIKESHARE_INFO_URL",
    "https://gbfs.citibikenyc.com/gbfs/en/station_information.json",
)
GBFS_STATUS_URL = os.getenv(
    "BIKESHARE_STATUS_URL",
    "https://gbfs.citibikenyc.com/gbfs/en/station_status.json",
)
SYSTEM_NAME = os.getenv("BIKESHARE_SYSTEM_NAME", "Citi Bike NYC")
NWS_POINT_LAT = float(os.getenv("NWS_POINT_LAT", "40.7580"))
NWS_POINT_LON = float(os.getenv("NWS_POINT_LON", "-73.9855"))
REQUEST_TIMEOUT = int(os.getenv("LIVE_DATA_TIMEOUT", "25"))
TRAFFIC_API_KEY = os.getenv("NY_TRAFFIC_API_KEY", "").strip()
TRAFFIC_EVENTS_URL = os.getenv("NY_TRAFFIC_EVENTS_URL", "https://511ny.org/api/v2/get/event")
TRAFFIC_CACHE_TTL = int(os.getenv("NY_TRAFFIC_CACHE_TTL", "180"))

_CACHE: Dict[str, Dict[str, Any]] = {}
_NY_METRO_COUNTIES = {"New York", "Kings", "Queens", "Bronx", "Richmond", "Hudson"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _fetch_json(url: str) -> Dict[str, Any]:
    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": "context-graph-mobility-demo"},
    )
    response.raise_for_status()
    return response.json()


def _cached(key: str, ttl_seconds: int, loader) -> Dict[str, Any]:
    cached = _CACHE.get(key)
    now = time.time()
    if cached and (now - cached["loaded_at"]) < ttl_seconds:
        return cached["value"]
    value = loader()
    _CACHE[key] = {"loaded_at": now, "value": value}
    return value


def _infer_zone(lat: float, lon: float, name: str) -> str:
    lowered = (name or "").lower()
    if lon < -74.06:
        return "Jersey Waterfront"
    if lat >= 40.80:
        return "Upper Manhattan / Bronx"
    if lat < 40.70 and lon < -73.94:
        return "Brooklyn Core"
    if lat < 40.72 and lon >= -73.94:
        return "Queens Waterfront"
    if -74.03 <= lon <= -73.97 and 40.70 <= lat < 40.735:
        return "Lower Manhattan"
    if -73.97 < lon <= -73.93 and 40.72 <= lat <= 40.80:
        return "Queens / LIC"
    if "brooklyn" in lowered or "prospect" in lowered:
        return "Brooklyn Core"
    return "Midtown / Manhattan Core"


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_miles = 3958.8
    d_lat = radians(lat2 - lat1)
    d_lon = radians(lon2 - lon1)
    a = (
        sin(d_lat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(d_lon / 2) ** 2
    )
    return radius_miles * 2 * atan2(sqrt(a), sqrt(1 - a))


def _to_local_xy(lat: float, lon: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    x = (lon - origin_lon) * cos(radians(origin_lat)) * 69.172
    y = (lat - origin_lat) * 69.0
    return x, y


def _point_to_segment_distance_miles(
    point_lat: float,
    point_lon: float,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
) -> float:
    origin_lat = (start_lat + end_lat + point_lat) / 3.0
    origin_lon = (start_lon + end_lon + point_lon) / 3.0
    px, py = _to_local_xy(point_lat, point_lon, origin_lat, origin_lon)
    ax, ay = _to_local_xy(start_lat, start_lon, origin_lat, origin_lon)
    bx, by = _to_local_xy(end_lat, end_lon, origin_lat, origin_lon)

    abx = bx - ax
    aby = by - ay
    ab_len_sq = (abx * abx) + (aby * aby)
    if ab_len_sq <= 1e-9:
        return sqrt(((px - ax) ** 2) + ((py - ay) ** 2))

    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t = max(0.0, min(1.0, t))
    closest_x = ax + (t * abx)
    closest_y = ay + (t * aby)
    return sqrt(((px - closest_x) ** 2) + ((py - closest_y) ** 2))


def _is_ny_metro_event(event: Dict[str, Any]) -> bool:
    county = str(event.get("County") or event.get("county") or "").strip()
    if county in _NY_METRO_COUNTIES:
        return True

    try:
        lat = float(event.get("Latitude") or event.get("latitude"))
        lon = float(event.get("Longitude") or event.get("longitude"))
    except (TypeError, ValueError):
        return False

    return 40.45 <= lat <= 40.95 and -74.30 <= lon <= -73.65


def _traffic_event_weight(event: Dict[str, Any]) -> float:
    event_type = str(event.get("event_type") or event.get("EventType") or "").lower()
    severity = str(event.get("severity") or event.get("Severity") or "").lower()
    lanes = str(event.get("lanes_affected") or event.get("LanesAffected") or "").lower()
    description = " ".join(
        [
            str(event.get("description") or event.get("Description") or ""),
            str(event.get("comment") or event.get("Comment") or ""),
        ]
    ).lower()

    base = {
        "closures": 3.0,
        "accidentsandincidents": 2.4,
        "roadwork": 1.7,
    }.get(event_type, 1.3)

    if any(token in severity for token in ["critical", "major", "severe", "high"]):
        base += 1.5
    elif any(token in severity for token in ["moderate", "medium"]):
        base += 0.8
    elif any(token in severity for token in ["minor", "low"]):
        base += 0.3

    is_full_closure = bool(event.get("is_full_closure") or event.get("IsFullClosure"))
    if is_full_closure:
        base += 2.0
    if "all lanes" in lanes or "all lanes" in description:
        base += 1.3
    elif "alternating" in lanes or "alternating" in description:
        base += 0.7

    return round(base, 2)


def _fallback_stations() -> List[Dict[str, Any]]:
    base = [
        {
            "station_id": "demo-times-square",
            "name": "W 43 St & 6 Ave",
            "lat": 40.7553,
            "lon": -73.9830,
            "capacity": 43,
            "num_bikes_available": 3,
            "num_docks_available": 40,
            "num_ebikes_available": 1,
        },
        {
            "station_id": "demo-union-square",
            "name": "E 17 St & Broadway",
            "lat": 40.7378,
            "lon": -73.9901,
            "capacity": 39,
            "num_bikes_available": 31,
            "num_docks_available": 8,
            "num_ebikes_available": 5,
        },
        {
            "station_id": "demo-fidi",
            "name": "Broad St & Bridge St",
            "lat": 40.7050,
            "lon": -74.0110,
            "capacity": 35,
            "num_bikes_available": 2,
            "num_docks_available": 33,
            "num_ebikes_available": 0,
        },
        {
            "station_id": "demo-dumbo",
            "name": "Old Fulton St",
            "lat": 40.7027,
            "lon": -73.9934,
            "capacity": 41,
            "num_bikes_available": 29,
            "num_docks_available": 12,
            "num_ebikes_available": 4,
        },
        {
            "station_id": "demo-lic",
            "name": "Queens Plaza North",
            "lat": 40.7516,
            "lon": -73.9407,
            "capacity": 32,
            "num_bikes_available": 25,
            "num_docks_available": 7,
            "num_ebikes_available": 3,
        },
    ]
    stations: List[Dict[str, Any]] = []
    for station in base:
        enriched = dict(station)
        capacity = max(int(enriched["capacity"]), 1)
        bikes = int(enriched["num_bikes_available"])
        docks = int(enriched["num_docks_available"])
        enriched["zone"] = _infer_zone(enriched["lat"], enriched["lon"], enriched["name"])
        enriched["bike_fill_ratio"] = round(bikes / capacity, 3)
        enriched["dock_fill_ratio"] = round(docks / capacity, 3)
        enriched["bike_deficit"] = max(int(round(capacity * 0.35)) - bikes, 0)
        enriched["bike_surplus"] = max(bikes - int(round(capacity * 0.55)), 0)
        enriched["dock_deficit"] = max(int(round(capacity * 0.30)) - docks, 0)
        enriched["reliability_score"] = round(1.0 - min(abs(0.5 - enriched["bike_fill_ratio"]), 0.5), 3)
        stations.append(enriched)
    return stations


def get_live_station_snapshot(force_refresh: bool = False) -> Dict[str, Any]:
    def loader() -> Dict[str, Any]:
        try:
            info_payload = _fetch_json(GBFS_INFO_URL)
            status_payload = _fetch_json(GBFS_STATUS_URL)
            info_rows = info_payload["data"]["stations"]
            status_rows = {
                row["station_id"]: row for row in status_payload["data"]["stations"]
            }

            stations: List[Dict[str, Any]] = []
            for info in info_rows:
                status = status_rows.get(info["station_id"])
                if not status:
                    continue

                capacity = int(info.get("capacity") or 0)
                bikes = int(status.get("num_bikes_available") or 0)
                docks = int(status.get("num_docks_available") or 0)
                if capacity <= 0:
                    capacity = max(bikes + docks, 1)
                lat = float(info["lat"])
                lon = float(info["lon"])
                zone = _infer_zone(lat, lon, info.get("name", ""))
                fill_ratio = bikes / float(capacity)
                dock_ratio = docks / float(capacity)
                stations.append(
                    {
                        "station_id": info["station_id"],
                        "external_id": info.get("external_id"),
                        "short_name": info.get("short_name"),
                        "name": info["name"],
                        "lat": lat,
                        "lon": lon,
                        "zone": zone,
                        "capacity": capacity,
                        "num_bikes_available": bikes,
                        "num_docks_available": docks,
                        "num_ebikes_available": int(status.get("num_ebikes_available") or 0),
                        "is_renting": bool(status.get("is_renting", True)),
                        "is_returning": bool(status.get("is_returning", True)),
                        "bike_fill_ratio": round(fill_ratio, 3),
                        "dock_fill_ratio": round(dock_ratio, 3),
                        "bike_deficit": max(int(round(capacity * 0.35)) - bikes, 0),
                        "bike_surplus": max(bikes - int(round(capacity * 0.55)), 0),
                        "dock_deficit": max(int(round(capacity * 0.30)) - docks, 0),
                        "reliability_score": round(
                            1.0 - min(abs(0.5 - fill_ratio), 0.5), 3
                        ),
                        "last_reported": status.get("last_reported"),
                    }
                )

            stations = [
                station for station in stations if station["capacity"] >= 10
            ]
            top_shortage = sorted(
                stations,
                key=lambda item: (item["bike_deficit"], item["capacity"]),
                reverse=True,
            )[:8]
            top_surplus = sorted(
                stations,
                key=lambda item: (item["bike_surplus"], item["capacity"]),
                reverse=True,
            )[:8]
            top_dock_pressure = sorted(
                stations,
                key=lambda item: (item["dock_deficit"], item["capacity"]),
                reverse=True,
            )[:8]

            zone_counts: Dict[str, int] = {}
            for station in stations:
                zone_counts[station["zone"]] = zone_counts.get(station["zone"], 0) + 1

            return {
                "system_name": SYSTEM_NAME,
                "data_mode": "live",
                "snapshot_at": _utc_now_iso(),
                "stations": stations,
                "top_shortage_stations": top_shortage,
                "top_surplus_stations": top_surplus,
                "top_dock_pressure_stations": top_dock_pressure,
                "summary": {
                    "station_count": len(stations),
                    "zones_covered": len(zone_counts),
                    "total_bikes_available": sum(
                        item["num_bikes_available"] for item in stations
                    ),
                    "total_docks_available": sum(
                        item["num_docks_available"] for item in stations
                    ),
                },
            }
        except Exception:
            fallback = _fallback_stations()
            return {
                "system_name": SYSTEM_NAME,
                "data_mode": "fallback",
                "snapshot_at": _utc_now_iso(),
                "stations": fallback,
                "top_shortage_stations": sorted(
                    fallback,
                    key=lambda item: item["bike_deficit"],
                    reverse=True,
                ),
                "top_surplus_stations": sorted(
                    fallback,
                    key=lambda item: item["bike_surplus"],
                    reverse=True,
                ),
                "top_dock_pressure_stations": sorted(
                    fallback,
                    key=lambda item: item["dock_deficit"],
                    reverse=True,
                ),
                "summary": {
                    "station_count": len(fallback),
                    "zones_covered": len({item["zone"] for item in fallback}),
                    "total_bikes_available": sum(
                        item["num_bikes_available"] for item in fallback
                    ),
                    "total_docks_available": sum(
                        item["num_docks_available"] for item in fallback
                    ),
                },
            }

    if force_refresh:
        _CACHE.pop("stations", None)
    return _cached("stations", 90, loader)


def get_weather_context(force_refresh: bool = False) -> Dict[str, Any]:
    def loader() -> Dict[str, Any]:
        try:
            base_headers = {"User-Agent": "context-graph-mobility-demo"}
            point_url = "https://api.weather.gov/points/{lat},{lon}".format(
                lat=NWS_POINT_LAT,
                lon=NWS_POINT_LON,
            )
            point_payload = requests.get(
                point_url,
                timeout=REQUEST_TIMEOUT,
                headers=base_headers,
            ).json()
            forecast_url = point_payload["properties"]["forecastHourly"]
            forecast_payload = requests.get(
                forecast_url,
                timeout=REQUEST_TIMEOUT,
                headers=base_headers,
            ).json()
            periods = forecast_payload["properties"]["periods"][:6]
            alerts_payload = requests.get(
                "https://api.weather.gov/alerts/active?point={lat},{lon}".format(
                    lat=NWS_POINT_LAT,
                    lon=NWS_POINT_LON,
                ),
                timeout=REQUEST_TIMEOUT,
                headers=base_headers,
            ).json()
            alerts = alerts_payload.get("features", [])

            headline = periods[0]["shortForecast"] if periods else "No forecast"
            lowered = " ".join(period["shortForecast"] for period in periods).lower()
            disruption_level = "low"
            if any(term in lowered for term in ["snow", "thunderstorm", "heavy rain"]):
                disruption_level = "high"
            elif any(term in lowered for term in ["rain", "wind", "showers"]):
                disruption_level = "medium"

            return {
                "data_mode": "live",
                "fetched_at": _utc_now_iso(),
                "headline": headline,
                "temperature_f": periods[0]["temperature"] if periods else None,
                "periods": [
                    {
                        "start": item["startTime"],
                        "temperature_f": item["temperature"],
                        "forecast": item["shortForecast"],
                    }
                    for item in periods
                ],
                "alert_count": len(alerts),
                "alerts": [
                    {
                        "event": feature["properties"].get("event"),
                        "headline": feature["properties"].get("headline"),
                    }
                    for feature in alerts[:3]
                ],
                "disruption_level": disruption_level,
            }
        except Exception:
            return {
                "data_mode": "fallback",
                "fetched_at": _utc_now_iso(),
                "headline": "Fair conditions",
                "temperature_f": 62,
                "periods": [],
                "alert_count": 0,
                "alerts": [],
                "disruption_level": "low",
            }

    if force_refresh:
        _CACHE.pop("weather", None)
    return _cached("weather", 300, loader)


def get_traffic_context(force_refresh: bool = False) -> Dict[str, Any]:
    def loader() -> Dict[str, Any]:
        if not TRAFFIC_API_KEY:
            return {
                "provider": "511NY",
                "enabled": False,
                "data_mode": "disabled",
                "fetched_at": _utc_now_iso(),
                "event_count": 0,
                "metro_event_count": 0,
                "severe_event_count": 0,
                "events": [],
                "summary": "511NY traffic layer is disabled until a developer key is configured.",
            }

        try:
            payload = requests.get(
                TRAFFIC_EVENTS_URL,
                params={"key": TRAFFIC_API_KEY, "format": "json"},
                timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": "context-graph-mobility-demo"},
            ).json()
            rows = payload if isinstance(payload, list) else []
            metro_events: List[Dict[str, Any]] = []
            for row in rows:
                if not _is_ny_metro_event(row):
                    continue
                try:
                    lat = float(row.get("Latitude"))
                    lon = float(row.get("Longitude"))
                except (TypeError, ValueError):
                    continue
                parsed = {
                    "id": str(row.get("ID") or row.get("SourceId") or ""),
                    "organization": row.get("Organization"),
                    "roadway_name": row.get("RoadwayName"),
                    "direction_of_travel": row.get("DirectionOfTravel"),
                    "description": row.get("Description"),
                    "comment": row.get("Comment"),
                    "lanes_affected": row.get("LanesAffected"),
                    "latitude": lat,
                    "longitude": lon,
                    "event_type": row.get("EventType"),
                    "event_sub_type": row.get("EventSubType"),
                    "is_full_closure": bool(row.get("IsFullClosure")),
                    "severity": row.get("Severity"),
                    "county": row.get("County"),
                    "state": row.get("State"),
                    "last_updated": row.get("LastUpdated"),
                }
                parsed["weight"] = _traffic_event_weight(parsed)
                metro_events.append(parsed)

            metro_events.sort(key=lambda item: item.get("weight", 0), reverse=True)
            severe_count = sum(1 for item in metro_events if item.get("weight", 0) >= 4.0)
            return {
                "provider": "511NY",
                "enabled": True,
                "data_mode": "live",
                "fetched_at": _utc_now_iso(),
                "event_count": len(rows),
                "metro_event_count": len(metro_events),
                "severe_event_count": severe_count,
                "events": metro_events,
                "summary": "{count} metro traffic events active, {severe} high-impact.".format(
                    count=len(metro_events),
                    severe=severe_count,
                ),
            }
        except Exception:
            return {
                "provider": "511NY",
                "enabled": False,
                "data_mode": "fallback",
                "fetched_at": _utc_now_iso(),
                "event_count": 0,
                "metro_event_count": 0,
                "severe_event_count": 0,
                "events": [],
                "summary": "Traffic feed unavailable; routing falls back to distance and weather only.",
            }

    if force_refresh:
        _CACHE.pop("traffic", None)
    return _cached("traffic", TRAFFIC_CACHE_TTL, loader)


def corridor_traffic_context(
    source_station: Dict[str, Any],
    target_station: Dict[str, Any],
    traffic_context: Dict[str, Any],
) -> Dict[str, Any]:
    if not traffic_context.get("enabled"):
        return {
            "traffic_delay_minutes": 0,
            "traffic_penalty_score": 0.0,
            "traffic_event_count": 0,
            "traffic_summary": traffic_context.get("summary", "Traffic layer disabled."),
            "traffic_events": [],
        }

    source_lat = float(source_station["lat"])
    source_lon = float(source_station["lon"])
    target_lat = float(target_station["lat"])
    target_lon = float(target_station["lon"])
    corridor_length = _haversine_miles(source_lat, source_lon, target_lat, target_lon)
    corridor_buffer = min(max(0.45, corridor_length * 0.7), 1.8)

    relevant: List[Dict[str, Any]] = []
    for event in traffic_context.get("events", []):
        distance = _point_to_segment_distance_miles(
            float(event["latitude"]),
            float(event["longitude"]),
            source_lat,
            source_lon,
            target_lat,
            target_lon,
        )
        if distance > corridor_buffer:
            continue

        if distance <= 0.15:
            proximity_factor = 1.25
        elif distance <= 0.4:
            proximity_factor = 1.0
        else:
            proximity_factor = max(0.35, 1.0 - (distance / max(corridor_buffer, 0.1)))

        event_score = round(float(event.get("weight", 1.0)) * proximity_factor, 2)
        enriched = dict(event)
        enriched["distance_to_corridor_miles"] = round(distance, 2)
        enriched["corridor_impact_score"] = event_score
        relevant.append(enriched)

    relevant.sort(key=lambda item: item["corridor_impact_score"], reverse=True)
    top_events = relevant[:3]
    total_penalty = round(min(sum(item["corridor_impact_score"] for item in top_events), 8.0), 2)
    delay_factor = 1.4 if corridor_length <= 1.5 else 1.8
    traffic_delay_minutes = int(round(min(total_penalty * delay_factor, 16)))

    if top_events:
        roads = [item.get("roadway_name") for item in top_events if item.get("roadway_name")]
        unique_roads = []
        for road in roads:
            if road not in unique_roads:
                unique_roads.append(road)
        road_text = ", ".join(unique_roads[:2]) if unique_roads else "nearby corridors"
        summary = "{count} nearby 511NY traffic events; est +{delay} min via {roads}.".format(
            count=len(top_events),
            delay=traffic_delay_minutes,
            roads=road_text,
        )
    else:
        summary = "No major 511NY traffic events near the selected move corridor."

    return {
        "traffic_delay_minutes": traffic_delay_minutes,
        "traffic_penalty_score": total_penalty,
        "traffic_event_count": len(top_events),
        "traffic_summary": summary,
        "traffic_events": top_events,
    }


def find_stations_by_prompt(
    prompt: str,
    stations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    lowered = (prompt or "").lower()
    matches: List[Dict[str, Any]] = []
    seen = set()
    for station in stations:
        name = station.get("name", "").lower()
        short_name = str(station.get("short_name") or "").lower()
        if name and name in lowered:
            if station["station_id"] not in seen:
                matches.append(station)
                seen.add(station["station_id"])
            continue
        if short_name and short_name in lowered:
            if station["station_id"] not in seen:
                matches.append(station)
                seen.add(station["station_id"])
    return matches


def find_station_by_prompt(
    prompt: str,
    stations: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    matches = find_stations_by_prompt(prompt, stations)
    return matches[0] if matches else None


def nearest_station_candidates(
    target_station: Dict[str, Any],
    stations: List[Dict[str, Any]],
    limit: int = 8,
) -> List[Tuple[Dict[str, Any], float]]:
    candidates: List[Tuple[Dict[str, Any], float]] = []
    for station in stations:
        if station["station_id"] == target_station["station_id"]:
            continue
        distance = _haversine_miles(
            target_station["lat"],
            target_station["lon"],
            station["lat"],
            station["lon"],
        )
        candidates.append((station, round(distance, 2)))
    candidates.sort(key=lambda item: item[1])
    return candidates[:limit]


def station_distance_miles(station_a: Dict[str, Any], station_b: Dict[str, Any]) -> float:
    return round(
        _haversine_miles(
            station_a["lat"],
            station_a["lon"],
            station_b["lat"],
            station_b["lon"],
        ),
        2,
    )


def build_dynamic_scenario_starters(
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
) -> List[Dict[str, Any]]:
    shortage = snapshot.get("top_shortage_stations", [])
    surplus = snapshot.get("top_surplus_stations", [])
    scenarios: List[Dict[str, Any]] = []
    if shortage:
        target = shortage[0]
        scenarios.append(
            {
                "title": "Where should I focus before the rush?",
                "request": "Where should I be focusing on moving bikes before the next rush?",
                "evidence": [],
            }
        )
        scenarios.append(
            {
                "title": "Look over the network for me",
                "request": "Look over the system and tell me where we should focus right now.",
                "evidence": [],
            }
        )
        scenarios.append(
            {
                "title": "Do we need one move or a few?",
                "request": (
                    "Can you take a look at the network and tell me whether we need one move right now or a couple of coordinated moves?"
                ),
                "evidence": [],
            }
        )
        if weather.get("headline"):
            scenarios.append(
                {
                    "title": "Factor in the current conditions",
                    "request": (
                        "Given what's happening in the system right now, and the current conditions outside, where should we focus first?"
                    ),
                    "evidence": [],
                }
            )
    elif surplus:
        scenarios.append(
            {
                "title": "Give me the next move",
                "request": "What should operations focus on next in the network?",
                "evidence": [],
            }
        )
    return scenarios
