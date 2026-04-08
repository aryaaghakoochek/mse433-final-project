import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import cos, pi, sin
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

try:
    import joblib
    from lightgbm import LGBMRegressor

    LIGHTGBM_AVAILABLE = True
except Exception:  # pragma: no cover - graceful fallback if package is unavailable
    joblib = None
    LGBMRegressor = None
    LIGHTGBM_AVAILABLE = False

NYC_TIMEZONE = os.getenv("MOBILITY_TIMEZONE", "America/New_York")
DEMAND_PROFILE_PATH = Path(
    os.getenv(
        "DEMAND_PROFILE_PATH",
        "data/citibike_demand_profiles.json",
    )
)
DEMAND_MODEL_PATH = Path(os.getenv("DEMAND_MODEL_PATH", "models/citibike_demand_lgbm.joblib"))
FORECAST_HORIZON_MINUTES = int(os.getenv("DEMAND_FORECAST_HORIZON_MINUTES", "90"))
OVERNIGHT_FORECAST_HORIZON_MINUTES = int(os.getenv("DEMAND_OVERNIGHT_FORECAST_HORIZON_MINUTES", "240"))
FORECAST_CHART_HOURS = int(os.getenv("DEMAND_CHART_HOURS", "12"))
FORECAST_PICKUP_RATE_PER_HOUR = float(os.getenv("DEMAND_PICKUP_RATE_PER_HOUR", "0.08"))
FORECAST_RETURN_RATE_PER_HOUR = float(os.getenv("DEMAND_RETURN_RATE_PER_HOUR", "0.073"))
DEMAND_MODEL_AUTOTRAIN = os.getenv("DEMAND_MODEL_AUTOTRAIN", "1") == "1"
FORECAST_CHART_ZONES = [
    "Lower Manhattan",
    "Midtown / Manhattan Core",
    "Brooklyn Core",
    "Queens / LIC",
    "Upper Manhattan / Bronx",
]

_FALLBACK_PROFILES: Dict[str, Any] = {
    "metadata": {
        "source": "starter_historical_prior",
        "notes": "Bundled demand priors that can be replaced by profiles built from official Citi Bike trip data.",
    },
    "zones": {
        "Lower Manhattan": {
            "weekday_pickups": [0.18, 0.12, 0.1, 0.08, 0.09, 0.18, 0.42, 0.72, 0.88, 0.74, 0.6, 0.56, 0.58, 0.61, 0.67, 0.8, 0.97, 1.0, 0.9, 0.7, 0.52, 0.4, 0.3, 0.22],
            "weekday_returns": [0.1, 0.08, 0.07, 0.06, 0.08, 0.19, 0.56, 0.91, 1.0, 0.82, 0.63, 0.54, 0.5, 0.48, 0.53, 0.62, 0.7, 0.77, 0.68, 0.48, 0.34, 0.24, 0.17, 0.12],
            "weekend_pickups": [0.14, 0.11, 0.09, 0.08, 0.09, 0.13, 0.18, 0.26, 0.38, 0.48, 0.57, 0.66, 0.73, 0.79, 0.84, 0.89, 0.94, 0.96, 0.87, 0.73, 0.56, 0.42, 0.3, 0.2],
            "weekend_returns": [0.12, 0.1, 0.08, 0.07, 0.08, 0.11, 0.16, 0.23, 0.33, 0.45, 0.58, 0.68, 0.77, 0.83, 0.87, 0.9, 0.92, 0.93, 0.82, 0.68, 0.51, 0.36, 0.25, 0.17],
        },
        "Midtown / Manhattan Core": {
            "weekday_pickups": [0.14, 0.1, 0.08, 0.07, 0.09, 0.18, 0.38, 0.64, 0.8, 0.73, 0.6, 0.55, 0.56, 0.58, 0.61, 0.72, 0.86, 0.92, 0.84, 0.64, 0.46, 0.32, 0.23, 0.17],
            "weekday_returns": [0.11, 0.09, 0.08, 0.07, 0.09, 0.19, 0.44, 0.75, 0.9, 0.8, 0.66, 0.58, 0.53, 0.5, 0.52, 0.59, 0.67, 0.73, 0.64, 0.47, 0.34, 0.24, 0.17, 0.12],
            "weekend_pickups": [0.12, 0.09, 0.08, 0.07, 0.08, 0.11, 0.16, 0.22, 0.31, 0.41, 0.53, 0.64, 0.73, 0.79, 0.84, 0.9, 0.95, 0.97, 0.88, 0.72, 0.54, 0.39, 0.28, 0.18],
            "weekend_returns": [0.1, 0.08, 0.07, 0.06, 0.07, 0.1, 0.14, 0.2, 0.29, 0.39, 0.5, 0.61, 0.69, 0.75, 0.8, 0.85, 0.89, 0.91, 0.82, 0.67, 0.5, 0.35, 0.24, 0.16],
        },
        "Brooklyn Core": {
            "weekday_pickups": [0.09, 0.07, 0.06, 0.05, 0.08, 0.2, 0.54, 0.86, 0.98, 0.77, 0.58, 0.49, 0.45, 0.44, 0.48, 0.59, 0.73, 0.83, 0.78, 0.62, 0.43, 0.28, 0.18, 0.12],
            "weekday_returns": [0.16, 0.12, 0.1, 0.08, 0.08, 0.14, 0.24, 0.37, 0.46, 0.5, 0.54, 0.57, 0.6, 0.63, 0.68, 0.78, 0.9, 1.0, 0.96, 0.78, 0.57, 0.39, 0.26, 0.18],
            "weekend_pickups": [0.13, 0.1, 0.08, 0.07, 0.08, 0.11, 0.15, 0.2, 0.28, 0.38, 0.51, 0.63, 0.74, 0.82, 0.9, 0.97, 1.0, 0.98, 0.88, 0.7, 0.5, 0.34, 0.22, 0.15],
            "weekend_returns": [0.14, 0.11, 0.09, 0.07, 0.08, 0.11, 0.15, 0.2, 0.26, 0.35, 0.46, 0.58, 0.68, 0.77, 0.85, 0.91, 0.95, 0.94, 0.84, 0.66, 0.47, 0.31, 0.21, 0.14],
        },
        "Queens Waterfront": {
            "weekday_pickups": [0.08, 0.06, 0.05, 0.05, 0.07, 0.18, 0.49, 0.79, 0.92, 0.72, 0.55, 0.47, 0.44, 0.43, 0.47, 0.58, 0.71, 0.81, 0.75, 0.58, 0.4, 0.27, 0.18, 0.12],
            "weekday_returns": [0.15, 0.11, 0.09, 0.08, 0.08, 0.13, 0.23, 0.34, 0.42, 0.47, 0.52, 0.56, 0.59, 0.63, 0.69, 0.81, 0.94, 1.0, 0.92, 0.72, 0.52, 0.35, 0.24, 0.17],
            "weekend_pickups": [0.11, 0.09, 0.08, 0.07, 0.07, 0.09, 0.13, 0.18, 0.25, 0.35, 0.46, 0.58, 0.69, 0.78, 0.86, 0.92, 0.96, 0.95, 0.84, 0.66, 0.47, 0.32, 0.22, 0.15],
            "weekend_returns": [0.12, 0.1, 0.08, 0.07, 0.07, 0.09, 0.12, 0.16, 0.22, 0.31, 0.42, 0.54, 0.65, 0.73, 0.81, 0.88, 0.92, 0.91, 0.8, 0.62, 0.44, 0.29, 0.2, 0.14],
        },
        "Queens / LIC": {
            "weekday_pickups": [0.08, 0.06, 0.05, 0.05, 0.08, 0.2, 0.52, 0.83, 0.95, 0.74, 0.56, 0.48, 0.45, 0.45, 0.49, 0.61, 0.75, 0.84, 0.77, 0.59, 0.41, 0.28, 0.19, 0.13],
            "weekday_returns": [0.14, 0.1, 0.09, 0.08, 0.08, 0.13, 0.22, 0.34, 0.43, 0.48, 0.52, 0.56, 0.6, 0.65, 0.71, 0.82, 0.94, 1.0, 0.91, 0.71, 0.51, 0.34, 0.23, 0.16],
            "weekend_pickups": [0.1, 0.08, 0.07, 0.07, 0.07, 0.09, 0.13, 0.18, 0.25, 0.34, 0.45, 0.57, 0.68, 0.77, 0.85, 0.92, 0.96, 0.95, 0.84, 0.66, 0.47, 0.31, 0.21, 0.14],
            "weekend_returns": [0.11, 0.09, 0.08, 0.07, 0.07, 0.09, 0.12, 0.16, 0.22, 0.3, 0.41, 0.53, 0.64, 0.73, 0.81, 0.88, 0.92, 0.91, 0.79, 0.61, 0.43, 0.28, 0.19, 0.13],
        },
        "Upper Manhattan / Bronx": {
            "weekday_pickups": [0.09, 0.07, 0.06, 0.06, 0.08, 0.17, 0.41, 0.65, 0.74, 0.61, 0.49, 0.44, 0.42, 0.43, 0.47, 0.58, 0.71, 0.78, 0.72, 0.56, 0.39, 0.26, 0.18, 0.12],
            "weekday_returns": [0.12, 0.09, 0.08, 0.07, 0.07, 0.11, 0.19, 0.28, 0.35, 0.4, 0.45, 0.49, 0.53, 0.58, 0.64, 0.74, 0.86, 0.95, 0.88, 0.68, 0.48, 0.32, 0.22, 0.15],
            "weekend_pickups": [0.1, 0.08, 0.07, 0.06, 0.07, 0.09, 0.12, 0.17, 0.24, 0.33, 0.43, 0.54, 0.64, 0.72, 0.79, 0.85, 0.89, 0.88, 0.77, 0.6, 0.43, 0.29, 0.2, 0.13],
            "weekend_returns": [0.11, 0.09, 0.08, 0.07, 0.07, 0.08, 0.11, 0.15, 0.21, 0.28, 0.38, 0.49, 0.59, 0.67, 0.75, 0.81, 0.85, 0.84, 0.74, 0.58, 0.41, 0.27, 0.18, 0.12],
        },
        "Jersey Waterfront": {
            "weekday_pickups": [0.08, 0.06, 0.05, 0.05, 0.07, 0.18, 0.45, 0.73, 0.84, 0.67, 0.51, 0.45, 0.43, 0.44, 0.48, 0.59, 0.72, 0.82, 0.76, 0.59, 0.42, 0.29, 0.2, 0.13],
            "weekday_returns": [0.13, 0.1, 0.08, 0.07, 0.07, 0.12, 0.21, 0.33, 0.41, 0.46, 0.5, 0.54, 0.58, 0.62, 0.69, 0.79, 0.91, 0.98, 0.9, 0.7, 0.5, 0.34, 0.23, 0.16],
            "weekend_pickups": [0.11, 0.09, 0.08, 0.07, 0.08, 0.1, 0.13, 0.18, 0.25, 0.34, 0.45, 0.56, 0.66, 0.75, 0.83, 0.89, 0.93, 0.92, 0.82, 0.65, 0.46, 0.31, 0.21, 0.14],
            "weekend_returns": [0.11, 0.09, 0.08, 0.07, 0.07, 0.09, 0.12, 0.16, 0.22, 0.3, 0.4, 0.51, 0.61, 0.7, 0.78, 0.84, 0.88, 0.87, 0.77, 0.6, 0.43, 0.29, 0.2, 0.14],
        },
    },
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _local_time(now_utc: datetime) -> datetime:
    return now_utc.astimezone(ZoneInfo(NYC_TIMEZONE))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not denominator:
        return 0.0
    return numerator / denominator


def _forecast_horizon_for_hour(hour: int) -> int:
    if hour >= 23 or hour < 7:
        return OVERNIGHT_FORECAST_HORIZON_MINUTES
    return FORECAST_HORIZON_MINUTES


def load_historical_demand_profiles() -> Dict[str, Any]:
    if DEMAND_PROFILE_PATH.exists():
        try:
            with DEMAND_PROFILE_PATH.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("zones"):
                return payload
        except Exception:
            pass
    return _FALLBACK_PROFILES


def _make_feature_row(zone: str, local_dt: datetime) -> Dict[str, Any]:
    hour = local_dt.hour
    weekday_index = local_dt.weekday()
    is_weekend = weekday_index >= 5
    return {
        "zone": zone,
        "hour": hour,
        "weekday_index": weekday_index,
        "is_weekend": int(is_weekend),
        "is_morning_peak": int(7 <= hour <= 10),
        "is_evening_peak": int(16 <= hour <= 19),
        "is_midday": int(11 <= hour <= 15),
        "is_late_evening": int(20 <= hour <= 22),
        "is_overnight": int(hour >= 23 or hour <= 5),
        "hour_sin": round(sin((2 * pi * hour) / 24.0), 6),
        "hour_cos": round(cos((2 * pi * hour) / 24.0), 6),
    }


def _prepare_feature_frame(rows: List[Dict[str, Any]], feature_columns: Optional[List[str]] = None) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame = pd.get_dummies(frame, columns=["zone"], prefix="zone")
    if feature_columns is not None:
        for column in feature_columns:
            if column not in frame.columns:
                frame[column] = 0
        frame = frame[feature_columns]
    return frame


def _training_rows_from_profiles(profiles: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    zones = profiles.get("zones", {})
    weekday_anchor = datetime(2026, 1, 7, tzinfo=ZoneInfo(NYC_TIMEZONE))
    weekend_anchor = datetime(2026, 1, 10, tzinfo=ZoneInfo(NYC_TIMEZONE))
    for zone, profile in zones.items():
        for day_type, anchor in (("weekday", weekday_anchor), ("weekend", weekend_anchor)):
            pickup_curve = profile.get(f"{day_type}_pickups", [])
            return_curve = profile.get(f"{day_type}_returns", [])
            for hour in range(24):
                local_dt = anchor.replace(hour=hour, minute=0, second=0, microsecond=0)
                feature_row = _make_feature_row(zone, local_dt)
                feature_row["pickup_target"] = float(pickup_curve[hour]) if hour < len(pickup_curve) else 0.0
                feature_row["return_target"] = float(return_curve[hour]) if hour < len(return_curve) else 0.0
                rows.append(feature_row)
    return pd.DataFrame(rows)


def _train_lightgbm_bundle(profiles: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not LIGHTGBM_AVAILABLE:
        return None

    training_frame = _training_rows_from_profiles(profiles)
    if training_frame.empty:
        return None

    feature_frame = _prepare_feature_frame(training_frame.drop(columns=["pickup_target", "return_target"]).to_dict("records"))
    pickup_target = training_frame["pickup_target"]
    return_target = training_frame["return_target"]

    common_params = {
        "objective": "regression",
        "n_estimators": 160,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 8,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.15,
        "reg_lambda": 1.5,
        "random_state": 42,
        "n_jobs": 1,
        "verbose": -1,
    }

    pickup_model = LGBMRegressor(**common_params)
    return_model = LGBMRegressor(**common_params)
    pickup_model.fit(feature_frame, pickup_target)
    return_model.fit(feature_frame, return_target)

    profile_meta = profiles.get("metadata", {})
    return {
        "pickup_model": pickup_model,
        "return_model": return_model,
        "feature_columns": list(feature_frame.columns),
        "metadata": {
            "trained_from_source": profile_meta.get("source", "starter_historical_prior"),
            "training_rows": int(len(training_frame)),
            "trip_rows_used": int(profile_meta.get("trip_rows_used", 0) or 0),
            "zone_count": int(len(profiles.get("zones", {}))),
            "model_family": "lightgbm_regressor",
            "display_name": "LightGBM demand regressor",
            "detail": (
                "A LightGBMRegressor pair predicts zone-level pickup and return intensity "
                "from zone, hour, weekday, and peak-window features, then the live decision "
                "layer adapts that zone forecast to each individual station."
            ),
        },
    }


@lru_cache(maxsize=1)
def load_lightgbm_bundle() -> Optional[Dict[str, Any]]:
    profiles = load_historical_demand_profiles()
    if LIGHTGBM_AVAILABLE and DEMAND_MODEL_PATH.exists() and joblib is not None:
        try:
            bundle = joblib.load(DEMAND_MODEL_PATH)
            if isinstance(bundle, dict) and bundle.get("pickup_model") and bundle.get("return_model"):
                return bundle
        except Exception:
            pass

    if not DEMAND_MODEL_AUTOTRAIN or not LIGHTGBM_AVAILABLE:
        return None

    bundle = _train_lightgbm_bundle(profiles)
    if bundle and joblib is not None:
        try:
            DEMAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, DEMAND_MODEL_PATH)
        except Exception:
            pass
    return bundle


def _predict_zone_curve_value(
    bundle: Dict[str, Any],
    zone: str,
    local_dt: datetime,
    weather_multiplier: float,
) -> Dict[str, float]:
    feature_row = _make_feature_row(zone, local_dt)
    feature_frame = _prepare_feature_frame([feature_row], bundle.get("feature_columns") or [])
    pickup_value = float(bundle["pickup_model"].predict(feature_frame)[0]) * weather_multiplier
    return_value = float(bundle["return_model"].predict(feature_frame)[0]) * weather_multiplier
    pickup_value = max(min(pickup_value, 1.25), 0.0)
    return_value = max(min(return_value, 1.25), 0.0)
    return {
        "pickup_pressure": round(pickup_value, 3),
        "return_pressure": round(return_value, 3),
        "net_pressure": round(pickup_value - return_value, 3),
    }


def get_time_context(now_utc: datetime = None) -> Dict[str, Any]:
    now_utc = now_utc or _utc_now()
    local_dt = _local_time(now_utc)
    weekday_index = local_dt.weekday()
    hour = local_dt.hour
    minute = local_dt.minute
    is_weekend = weekday_index >= 5
    is_morning_peak = 7 <= hour <= 10
    is_evening_peak = 16 <= hour <= 19
    forecast_horizon_minutes = _forecast_horizon_for_hour(hour)

    if is_morning_peak:
        peak_label = "morning_peak"
    elif is_evening_peak:
        peak_label = "evening_peak"
    elif 11 <= hour <= 15:
        peak_label = "midday"
    elif 20 <= hour <= 22:
        peak_label = "late_evening"
    elif hour >= 23 or hour <= 5:
        peak_label = "overnight"
    else:
        peak_label = "shoulder"

    return {
        "utc_timestamp": now_utc.replace(microsecond=0).isoformat(),
        "local_timestamp": local_dt.replace(microsecond=0).isoformat(),
        "timezone": NYC_TIMEZONE,
        "hour": hour,
        "minute": minute,
        "weekday_index": weekday_index,
        "weekday_name": local_dt.strftime("%A"),
        "is_weekend": is_weekend,
        "is_morning_peak": is_morning_peak,
        "is_evening_peak": is_evening_peak,
        "peak_label": peak_label,
        "forecast_horizon_minutes": forecast_horizon_minutes,
    }


def _weather_multiplier(weather: Dict[str, Any]) -> float:
    level = weather.get("disruption_level", "low")
    if level == "high":
        return 0.8
    if level == "medium":
        return 0.9
    return 1.0


def _profile_for_zone(zone: str, profiles: Dict[str, Any]) -> Dict[str, List[float]]:
    zones = profiles.get("zones", {})
    if zone in zones:
        return zones[zone]
    return zones.get("Midtown / Manhattan Core", _FALLBACK_PROFILES["zones"]["Midtown / Manhattan Core"])


def _model_metadata(profiles: Dict[str, Any], data_mode: str, bundle: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    if bundle:
        meta = bundle.get("metadata", {})
        trip_rows_used = int(meta.get("trip_rows_used", 0) or 0)
        zone_count = int(meta.get("zone_count", 0) or 0)
        detail = meta.get("detail", "A LightGBMRegressor pair predicts zone-level pickup and return intensity.")
        if trip_rows_used:
            detail = (
                "{detail} The current bundle was trained from {trip_rows:,} official Citi Bike trips "
                "aggregated across {zone_count} operating zones."
            ).format(
                detail=detail,
                trip_rows=trip_rows_used,
                zone_count=zone_count or len(profiles.get("zones", {})),
            )
        return {
            "source": meta.get("trained_from_source", profiles.get("metadata", {}).get("source", "starter_historical_prior")),
            "display_name": meta.get("display_name", "LightGBM demand regressor"),
            "family": meta.get("model_family", "lightgbm_regressor"),
            "detail": detail,
            "data_mode": data_mode,
        }
    source = profiles.get("metadata", {}).get("source", "starter_historical_prior")
    if source == "citibike_trip_history_profile_builder":
        display_name = "Trip-history demand baseline"
        family = "regularized_time_series_baseline"
        detail = "Built from Citi Bike trip history with shrinkage across zones and hours."
    else:
        display_name = "Starter historical demand baseline"
        family = "starter_time_series_prior"
        detail = "Bundled hourly priors used when no trip-history-derived profile file is loaded."
    return {
        "source": source,
        "display_name": display_name,
        "family": family,
        "detail": detail,
        "data_mode": data_mode,
    }


def _build_zone_forecast_preview(
    profiles: Dict[str, Any],
    time_context: Dict[str, Any],
    weather_multiplier: float,
    zone_capacity_totals: Dict[str, float],
    zones: List[str],
    model_bundle: Optional[Dict[str, Any]] = None,
    hours_ahead: int = FORECAST_CHART_HOURS,
) -> List[Dict[str, Any]]:
    day_key = "weekend" if time_context["is_weekend"] else "weekday"
    base_local_dt = datetime.fromisoformat(time_context["local_timestamp"])
    preview: List[Dict[str, Any]] = []
    for zone in zones:
        profile = _profile_for_zone(zone, profiles)
        pickup_curve = profile["{day}_pickups".format(day=day_key)]
        return_curve = profile["{day}_returns".format(day=day_key)]
        zone_capacity = float(zone_capacity_totals.get(zone) or 0)
        effective_capacity = max(zone_capacity, 100.0)
        points = []
        for offset in range(hours_ahead):
            future_dt = base_local_dt + timedelta(hours=offset)
            hour_index = future_dt.hour
            if model_bundle:
                prediction = _predict_zone_curve_value(model_bundle, zone, future_dt, weather_multiplier)
                pickup_pressure = float(prediction["pickup_pressure"])
                return_pressure = float(prediction["return_pressure"])
            else:
                pickup_pressure = round(float(pickup_curve[hour_index]) * weather_multiplier, 3)
                return_pressure = round(float(return_curve[hour_index]) * weather_multiplier, 3)
            estimated_bike_demand = int(round(effective_capacity * pickup_pressure * FORECAST_PICKUP_RATE_PER_HOUR))
            estimated_returns = int(round(effective_capacity * return_pressure * FORECAST_RETURN_RATE_PER_HOUR))
            points.append(
                {
                    "hour_offset": offset,
                    "hour": hour_index,
                    "label": future_dt.strftime("%-I %p"),
                    "pickup_pressure": pickup_pressure,
                    "return_pressure": return_pressure,
                    "estimated_bike_demand": estimated_bike_demand,
                    "estimated_returns": estimated_returns,
                    "estimated_net_bikes": estimated_bike_demand - estimated_returns,
                    "is_current_hour": offset == 0,
                }
            )
        current_point = points[0]
        preview.append(
            {
                "zone": zone,
                "current_hour_label": current_point["label"],
                "current_estimated_bike_demand": current_point["estimated_bike_demand"],
                "current_estimated_returns": current_point["estimated_returns"],
                "current_net_bikes": current_point["estimated_net_bikes"],
                "current_direction": "draining"
                if current_point["estimated_bike_demand"] >= current_point["estimated_returns"]
                else "filling",
                "points": points,
            }
        )
    return preview


def build_demand_context(snapshot: Dict[str, Any], weather: Dict[str, Any]) -> Dict[str, Any]:
    profiles = load_historical_demand_profiles()
    model_bundle = load_lightgbm_bundle()
    time_context = get_time_context()
    day_key = "weekend" if time_context["is_weekend"] else "weekday"
    hour = time_context["hour"]
    weather_multiplier = _weather_multiplier(weather)
    data_mode = "file" if DEMAND_PROFILE_PATH.exists() else "fallback"
    model_meta = _model_metadata(profiles, data_mode, model_bundle)
    base_local_dt = datetime.fromisoformat(time_context["local_timestamp"])

    zone_capacity_totals: Dict[str, float] = defaultdict(float)
    zone_station_counts: Dict[str, int] = defaultdict(int)
    for station in snapshot.get("stations", []):
        zone = station.get("zone") or "Unknown"
        zone_capacity_totals[zone] += float(station.get("capacity") or 0)
        zone_station_counts[zone] += 1

    zone_outlook: Dict[str, Dict[str, Any]] = {}
    for zone in sorted(zone_station_counts.keys()):
        profile = _profile_for_zone(zone, profiles)
        pickup_curve = profile["{day}_pickups".format(day=day_key)]
        return_curve = profile["{day}_returns".format(day=day_key)]
        if model_bundle:
            prediction = _predict_zone_curve_value(model_bundle, zone, base_local_dt, weather_multiplier)
            pickup_pressure = float(prediction["pickup_pressure"])
            return_pressure = float(prediction["return_pressure"])
        else:
            pickup_pressure = float(pickup_curve[hour]) * weather_multiplier
            return_pressure = float(return_curve[hour]) * weather_multiplier
        avg_capacity = _safe_ratio(zone_capacity_totals[zone], zone_station_counts[zone])
        zone_outlook[zone] = {
            "pickup_pressure": round(pickup_pressure, 3),
            "return_pressure": round(return_pressure, 3),
            "net_pressure": round(pickup_pressure - return_pressure, 3),
            "avg_capacity": round(avg_capacity, 2),
            "hour": hour,
            "day_type": day_key,
        }

    return {
        "data_mode": data_mode,
        "profile_source": model_meta["source"],
        "model_display_name": model_meta["display_name"],
        "model_family": model_meta["family"],
        "model_detail": model_meta["detail"],
        "profile_notes": profiles.get("metadata", {}).get("notes", ""),
        "time_context": time_context,
        "zone_outlook": zone_outlook,
        "model_path": str(DEMAND_MODEL_PATH) if model_bundle else None,
        "zone_forecast_preview": _build_zone_forecast_preview(
            profiles,
            time_context,
            weather_multiplier,
            zone_capacity_totals,
            FORECAST_CHART_ZONES,
            model_bundle=model_bundle,
            hours_ahead=FORECAST_CHART_HOURS,
        ),
    }


def forecast_station_demand(
    station: Dict[str, Any],
    demand_context: Dict[str, Any],
) -> Dict[str, Any]:
    zone = station.get("zone") or "Unknown"
    zone_profile = demand_context.get("zone_outlook", {}).get(zone, {})
    avg_capacity = float(zone_profile.get("avg_capacity") or station.get("capacity") or 1)
    capacity = float(station.get("capacity") or 1)
    station_weight = min(max(capacity / max(avg_capacity, 1.0), 0.65), 1.35)
    reliability_score = float(station.get("reliability_score") or 0.55)
    reliability_factor = min(max(0.92 + ((reliability_score - 0.5) * 0.35), 0.85), 1.1)
    bike_fill_ratio = float(station.get("bike_fill_ratio") or 0.0)
    dock_fill_ratio = float(station.get("dock_fill_ratio") or 0.0)
    pickup_pressure = float(zone_profile.get("pickup_pressure", 0.4))
    return_pressure = float(zone_profile.get("return_pressure", 0.4))
    forecast_horizon_minutes = int(
        (demand_context.get("time_context") or {}).get("forecast_horizon_minutes") or FORECAST_HORIZON_MINUTES
    )
    cycle_factor = forecast_horizon_minutes / 90.0

    service_state_factor = 1.0
    if pickup_pressure >= return_pressure and bike_fill_ratio < 0.18:
        service_state_factor += min(0.14, (0.18 - bike_fill_ratio) * 0.6)
    elif return_pressure > pickup_pressure and dock_fill_ratio < 0.18:
        service_state_factor += min(0.12, (0.18 - dock_fill_ratio) * 0.55)

    station_adjustment_factor = min(max(station_weight * reliability_factor * service_state_factor, 0.65), 1.4)

    expected_pickups = int(round(capacity * pickup_pressure * 0.12 * station_adjustment_factor * cycle_factor))
    expected_returns = int(round(capacity * return_pressure * 0.11 * station_adjustment_factor * cycle_factor))
    projected_bikes = max(
        float(station.get("num_bikes_available") or 0) - expected_pickups + expected_returns,
        0.0,
    )
    projected_docks = max(
        float(station.get("num_docks_available") or 0) + expected_pickups - expected_returns,
        0.0,
    )

    target_bike_floor = capacity * 0.22
    target_dock_floor = capacity * 0.18
    projected_bike_shortage = max(int(round(target_bike_floor - projected_bikes)), 0)
    projected_dock_shortage = max(int(round(target_dock_floor - projected_docks)), 0)

    if pickup_pressure >= return_pressure:
        direction = "draining"
    else:
        direction = "filling"

    return {
        "zone": zone,
        "hour": demand_context["time_context"]["hour"],
        "day_type": zone_profile.get("day_type", "weekday"),
        "forecast_horizon_minutes": forecast_horizon_minutes,
        "station_adjustment_factor": round(station_adjustment_factor, 3),
        "pickup_pressure": round(pickup_pressure, 3),
        "return_pressure": round(return_pressure, 3),
        "net_pressure": round(pickup_pressure - return_pressure, 3),
        "expected_pickups_90m": expected_pickups,
        "expected_returns_90m": expected_returns,
        "projected_bikes_90m": int(round(projected_bikes)),
        "projected_docks_90m": int(round(projected_docks)),
        "projected_bike_shortage": projected_bike_shortage,
        "projected_dock_shortage": projected_dock_shortage,
        "historical_direction": direction,
        "forecast_summary": (
            "{zone} is historically {direction} around {hour}:00 on {day_type}s. "
            "Expected next-{window}m pickups={pickups}, returns={returns}."
        ).format(
            zone=zone,
            direction=direction,
            hour=demand_context["time_context"]["hour"],
            day_type=zone_profile.get("day_type", "weekday"),
            window=demand_context["time_context"]["forecast_horizon_minutes"],
            pickups=expected_pickups,
            returns=expected_returns,
        ),
    }
