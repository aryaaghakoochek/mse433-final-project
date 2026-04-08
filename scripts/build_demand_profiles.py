"""
Build zone-level hourly demand profiles from Citi Bike trip history CSVs.

This script is intentionally lightweight: it aggregates trips into zone/hour
pickup and return counts, then applies shrinkage toward the global hourly shape
 so sparse zones do not overfit to small samples.

Example:
    PYTHONPATH=. .venv/bin/python scripts/build_demand_profiles.py \
        --input-glob "tripdata/*.csv" \
        --output data/citibike_demand_profiles.json
"""

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

from services.mobility_data import _infer_zone


DAY_TYPES = ("weekday", "weekend")
EVENT_TYPES = ("pickups", "returns")
SMOOTHING_ALPHA = 24.0


def _empty_hourly_counts() -> Dict[str, Dict[str, list]]:
    payload: Dict[str, Dict[str, list]] = {}
    for day_type in DAY_TYPES:
        payload[day_type] = {}
        for event_type in EVENT_TYPES:
            payload[day_type][event_type] = [0] * 24
    return payload


def _iter_trip_rows(paths: Iterable[str]):
    for path in paths:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                yield row


def _lookup(row: Dict[str, Any], *names: str) -> Any:
    lower_map = {str(key).strip().lower(): value for key, value in row.items()}
    for name in names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def _parse_hour_and_day(timestamp: Any) -> Tuple[int, str]:
    text = str(timestamp or "").strip()
    if not text:
        raise ValueError("missing timestamp")
    hour = int(text[11:13])
    day_type = "weekend" if Path(text[:10]).name else "weekday"
    # `YYYY-MM-DD` -> weekday index via simple importless parsing is not worth the risk.
    # Use datetime only at the boundary where it adds clarity.
    from datetime import datetime

    weekday_index = datetime.fromisoformat(text.replace("Z", "+00:00")).weekday()
    day_type = "weekend" if weekday_index >= 5 else "weekday"
    return hour, day_type


def _parse_zone(row: Dict[str, Any], prefix: str) -> str:
    lat = _lookup(row, f"{prefix}_station_latitude", f"{prefix} station latitude", f"{prefix}_lat")
    lon = _lookup(row, f"{prefix}_station_longitude", f"{prefix} station longitude", f"{prefix}_lon")
    name = _lookup(row, f"{prefix}_station_name", f"{prefix} station name", f"{prefix}_name") or ""
    try:
        return _infer_zone(float(lat), float(lon), str(name))
    except (TypeError, ValueError):
        lowered = str(name).lower()
        if "brooklyn" in lowered:
            return "Brooklyn Core"
        if "queens" in lowered or "lic" in lowered:
            return "Queens / LIC"
        if "jersey" in lowered or "hoboken" in lowered or "newport" in lowered:
            return "Jersey Waterfront"
        if "harlem" in lowered or "bronx" in lowered:
            return "Upper Manhattan / Bronx"
        if "downtown" in lowered or "fidi" in lowered or "vesey" in lowered or "wall" in lowered:
            return "Lower Manhattan"
        return "Midtown / Manhattan Core"


def _normalize_curve(curve: list) -> list:
    peak = max(curve) or 1.0
    return [round(value / peak, 4) for value in curve]


def _smoothed_curve(zone_curve: list, global_curve: list) -> list:
    zone_total = float(sum(zone_curve))
    global_total = float(sum(global_curve)) or 1.0
    smoothed = []
    for hour in range(24):
        expected = global_curve[hour] / global_total
        value = (zone_curve[hour] + (SMOOTHING_ALPHA * expected * max(zone_total, 1.0))) / (
            zone_total + SMOOTHING_ALPHA
        )
        smoothed.append(value)
    return _normalize_curve(smoothed)


def build_profiles(paths: Iterable[str]) -> Dict[str, Any]:
    zone_counts: Dict[str, Dict[str, Dict[str, list]]] = defaultdict(_empty_hourly_counts)
    global_counts = _empty_hourly_counts()
    trip_rows = 0

    for row in _iter_trip_rows(paths):
        try:
            started_hour, started_day = _parse_hour_and_day(
                _lookup(row, "started_at", "starttime", "start time")
            )
            ended_hour, ended_day = _parse_hour_and_day(
                _lookup(row, "ended_at", "stoptime", "stop time")
            )
            start_zone = _parse_zone(row, "start")
            end_zone = _parse_zone(row, "end")
        except Exception:
            continue

        zone_counts[start_zone][started_day]["pickups"][started_hour] += 1
        zone_counts[end_zone][ended_day]["returns"][ended_hour] += 1
        global_counts[started_day]["pickups"][started_hour] += 1
        global_counts[ended_day]["returns"][ended_hour] += 1
        trip_rows += 1

    zones: Dict[str, Any] = {}
    for zone, curves in sorted(zone_counts.items()):
        zones[zone] = {}
        for day_type in DAY_TYPES:
            for event_type in EVENT_TYPES:
                zones[zone]["{day}_{event}".format(day=day_type, event=event_type)] = _smoothed_curve(
                    curves[day_type][event_type],
                    global_counts[day_type][event_type],
                )

    return {
        "metadata": {
            "source": "citibike_trip_history_profile_builder",
            "notes": "Hourly zone demand priors built from Citi Bike trip-history CSVs with shrinkage toward the global hourly pattern.",
            "trip_rows_used": trip_rows,
            "smoothing_alpha": SMOOTHING_ALPHA,
        },
        "zones": zones,
    }


def main():
    parser = argparse.ArgumentParser(description="Build demand profiles from Citi Bike trip history CSVs.")
    parser.add_argument("--input-glob", required=True, help='Glob for trip CSV files, e.g. "tripdata/*.csv"')
    parser.add_argument("--output", default="data/citibike_demand_profiles.json", help="Output JSON path")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.input_glob))
    if not paths:
        raise SystemExit("No files matched: {glob}".format(glob=args.input_glob))

    payload = build_profiles(paths)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote demand profiles to", output_path)
    print("Zones:", len(payload.get("zones", {})))
    print("Trips used:", payload.get("metadata", {}).get("trip_rows_used", 0))


if __name__ == "__main__":
    main()
