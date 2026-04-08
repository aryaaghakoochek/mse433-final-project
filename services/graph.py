import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

DOMAIN_NAME = "bike_share_rebalancing"
SEED_PREFIX = "mobility_rebalancing_"


def _truncate(text: Any, limit: int = 96) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def _decision_display_name(payload: Dict[str, Any]) -> str:
    decision = str(payload.get("decision") or payload.get("response") or "Decision").upper()
    source = payload.get("source_station")
    target = payload.get("target_station")
    if source and target:
        return "{decision}: {source} -> {target}".format(
            decision=decision,
            source=source,
            target=target,
        )
    prompt = payload.get("prompt")
    if prompt:
        return "{decision}: {prompt}".format(decision=decision, prompt=_truncate(prompt, 88))
    return decision


def _add_display_fields(label: str, node_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    props = dict(payload)

    if label == "NetworkSnapshot":
        default_name = "Snapshot: {system} @ {time}".format(
            system=props.get("system_name") or "Network",
            time=props.get("snapshot_at") or "unknown time",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{stations} stations | {bikes} bikes | {docks} docks".format(
                stations=props.get("station_count", "unknown"),
                bikes=props.get("total_bikes_available", "unknown"),
                docks=props.get("total_docks_available", "unknown"),
            ),
        )
    elif label == "WeatherSnapshot":
        default_name = "Weather: {headline}".format(
            headline=props.get("headline") or "current conditions",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{headline} | alerts={alerts} | disruption={level}".format(
                headline=props.get("headline") or "current conditions",
                alerts=props.get("alert_count", 0),
                level=props.get("disruption_level") or "unknown",
            ),
        )
    elif label == "TrafficSnapshot":
        default_name = "Traffic: {provider}".format(
            provider=props.get("provider") or "511NY",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            props.get("summary")
            or "{count} metro events | mode={mode}".format(
                count=props.get("metro_event_count", 0),
                mode=props.get("data_mode") or "unknown",
            ),
        )
    elif label == "TrafficEvent":
        roadway = props.get("roadway_name") or "Unknown roadway"
        event_type = str(props.get("event_type") or "traffic_event").replace("_", " ").title()
        default_name = "{event_type}: {roadway}".format(
            event_type=event_type,
            roadway=roadway,
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{severity} | {county} | impact {score}".format(
                severity=props.get("severity") or "unknown severity",
                county=props.get("county") or "unknown county",
                score=props.get("corridor_impact_score", props.get("weight", 0)),
            ),
        )
    elif label == "MoveOption":
        action = props.get("recommended_action") or "MOVE"
        source = props.get("source_station") or "Unknown source"
        target = props.get("target_station") or "Unknown target"
        default_name = "Option #{rank}: {action} {source} -> {target}".format(
            rank=props.get("rank", "?"),
            action=action,
            source=source,
            target=target,
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{count} bikes | {distance} mi | {time} min | +{traffic} traffic | score {score}".format(
                count=props.get("bikes_to_move", 0),
                distance=props.get("travel_distance_miles", 0),
                time=props.get("travel_time_minutes", 0),
                traffic=props.get("traffic_delay_minutes", 0),
                score=props.get("benefit_score", 0),
            ),
        )
    elif label == "MovePlan":
        default_name = "Plan: {steps} steps | {bikes} bikes".format(
            steps=props.get("step_count", 0),
            bikes=props.get("total_bikes", 0),
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{steps} steps | {distance} mi total | {travel} min total".format(
                steps=props.get("step_count", 0),
                distance=props.get("total_distance_miles", 0),
                travel=props.get("total_travel_minutes", 0),
            ),
        )
    elif label == "PlanStep":
        action = props.get("recommended_action") or "MOVE"
        source = props.get("source_station") or "Unknown source"
        target = props.get("target_station") or "Unknown target"
        default_name = "Step {rank}: {action} {source} -> {target}".format(
            rank=props.get("step_number", "?"),
            action=action,
            source=source,
            target=target,
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{count} bikes | {distance} mi | {travel} min | score {score}".format(
                count=props.get("bikes_to_move", 0),
                distance=props.get("travel_distance_miles", 0),
                travel=props.get("travel_time_minutes", 0),
                score=props.get("plan_adjusted_score", props.get("benefit_score", 0)),
            ),
        )
    elif label == "Station":
        default_name = props.get("name") or node_id
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{zone} | bikes={bikes} | docks={docks}".format(
                zone=props.get("zone") or "Unknown zone",
                bikes=props.get("num_bikes_available", "unknown"),
                docks=props.get("num_docks_available", "unknown"),
            ),
        )
    elif label == "TimeContext":
        default_name = "Time Window: {peak}".format(
            peak=str(props.get("peak_label") or "current").replace("_", " ").title(),
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{local} | {weekday} | horizon={window}m".format(
                local=props.get("local_timestamp") or "unknown time",
                weekday=props.get("weekday_name") or "unknown day",
                window=props.get("forecast_horizon_minutes") or "unknown",
            ),
        )
    elif label == "DemandForecast":
        role = str(props.get("role") or "station").title()
        station_name = props.get("station_name") or "Unknown station"
        default_name = "{role} Forecast: {station}".format(role=role, station=station_name)
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{direction} | pickups={pickups} | returns={returns} | bike shortfall={shortfall}".format(
                direction=props.get("historical_direction") or "unknown flow",
                pickups=props.get("expected_pickups_90m", 0),
                returns=props.get("expected_returns_90m", 0),
                shortfall=props.get("projected_bike_shortage", 0),
            ),
        )
    elif label == "IntentProfile":
        request_type = str(props.get("request_type") or "request").replace("_", " ").title()
        default_name = "Intent: {request_type}".format(request_type=request_type)
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "plan size={plan_size} | rank moves={rank} | focus={focus}".format(
                plan_size=props.get("plan_size_preference", 1),
                rank="yes" if props.get("must_rank_moves") else "no",
                focus=props.get("focus_summary") or "system-wide network scan",
            ),
        )
    elif label == "PriorityProfile":
        default_name = "Priorities: shortage {shortage}, source {source}, distance {distance}, traffic {traffic}".format(
            shortage=props.get("projected_shortage_weight", "medium"),
            source=props.get("source_protection_weight", "medium"),
            distance=props.get("distance_sensitivity", "medium"),
            traffic=props.get("traffic_sensitivity", "medium"),
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault("summary", props.get("priority_summary") or default_name)
    elif label == "ScenarioConstraint":
        default_name = "Constraints: {summary}".format(
            summary=props.get("constraint_summary") or "No explicit hard constraints",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault("summary", props.get("constraint_summary") or "No explicit hard constraints")
    elif label == "OptimizationRun":
        default_name = "Optimization: {steps} steps | objective {objective}".format(
            steps=props.get("selected_step_count", 0),
            objective=props.get("objective_value", 0),
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            props.get("reason_plan_size_was_optimal")
            or "Optimization selected {steps} steps with objective {objective}".format(
                steps=props.get("selected_step_count", 0),
                objective=props.get("objective_value", 0),
            ),
        )
    elif label == "BindingConstraint":
        default_name = "Constraint: {name}".format(
            name=props.get("constraint_name") or "binding constraint",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{name} | count={count}".format(
                name=props.get("constraint_name") or "binding constraint",
                count=props.get("count", 0),
            ),
        )
    elif label == "RejectedMoveReason":
        default_name = "Rejected: {reason}".format(
            reason=props.get("reason_name") or "rejected move reason",
        )
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            "{reason} | count={count}".format(
                reason=props.get("reason_name") or "rejected move reason",
                count=props.get("count", 0),
            ),
        )
    elif label == "MarginalDecision":
        default_name = "Plan stop: marginal next move".format()
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
        props.setdefault(
            "summary",
            props.get("summary")
            or "next move value={value} | {reason}".format(
                value=props.get("marginal_value_of_next_move", 0),
                reason=props.get("reason_name") or "no further move was selected",
            ),
        )
    elif label == "Zone":
        default_name = props.get("name") or node_id
        props.setdefault("name", default_name)
        props.setdefault("title", default_name)
    else:
        if props.get("name"):
            props.setdefault("title", props["name"])
        else:
            props.setdefault("name", node_id)
            props.setdefault("title", props["name"])

    return props


def _get_driver():
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME")
    pwd = os.getenv("NEO4J_PASSWORD")
    if not uri or not user or not pwd:
        raise RuntimeError("NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD must be set")
    return GraphDatabase.driver(uri, auth=(user, pwd))


def _decision_filter(alias: str = "d") -> str:
    return (
        "("
        "coalesce({alias}.decision_domain, '') = '{domain}' "
        "OR coalesce({alias}.seed_source, '') STARTS WITH '{prefix}' "
        "OR coalesce({alias}.case_type, '') IN ['seed_mobility_case', 'runtime_mobility_decision']"
        ")"
    ).format(alias=alias, domain=DOMAIN_NAME, prefix=SEED_PREFIX)


def _sanitize_props(payload: Dict[str, Any]) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            props[key] = value
        elif isinstance(value, list):
            if all(isinstance(item, (str, int, float, bool)) or item is None for item in value):
                props[key] = [item for item in value if item is not None]
            else:
                props[key] = [str(item) for item in value]
        elif isinstance(value, dict):
            props[key] = ", ".join("{k}={v}".format(k=k, v=v) for k, v in value.items())
        else:
            props[key] = str(value)
    return props


def create_decision(decision_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    props.setdefault("name", _decision_display_name(props))
    props.setdefault("title", props["name"])
    if props.get("reasoning"):
        props.setdefault("summary", _truncate(props["reasoning"], 220))

    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MERGE (d:Decision {id: $id})
                SET d += $props
                """,
                id=decision_id,
                props=_sanitize_props(props),
            )


def get_decision(decision_id: str, database: Optional[str] = None) -> Optional[Dict[str, Any]]:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            rec = session.run(
                "MATCH (d:Decision {id: $id}) RETURN d LIMIT 1",
                id=decision_id,
            ).single()
            return dict(rec["d"]) if rec else None


def get_recent_decisions(limit: int = 20, database: Optional[str] = None) -> List[Dict[str, Any]]:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            result = session.run(
                """
                MATCH (d:Decision)
                WHERE """ + _decision_filter("d") + """
                RETURN d
                ORDER BY d.created_at DESC
                LIMIT $limit
                """,
                limit=limit,
            )
            return [dict(rec["d"]) for rec in result]


def create_actor(actor_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    props.setdefault("name", actor_id)
    props.setdefault("title", props["name"])

    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (a:Actor {id: $id}) SET a += $props",
                id=actor_id,
                props=_sanitize_props(props),
            )


def create_evidence(evidence_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    description = props.get("description") or evidence_id
    props.setdefault("name", "Evidence: {text}".format(text=_truncate(description, 80)))
    props.setdefault("title", props["name"])

    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (e:Evidence {id: $id}) SET e += $props",
                id=evidence_id,
                props=_sanitize_props(props),
            )


def link_actor_made_decision(actor_id: str, decision_id: str, database: Optional[str] = None) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (a:Actor {id: $actor_id}), (d:Decision {id: $decision_id})
                MERGE (a)-[:MADE]->(d)
                """,
                actor_id=actor_id,
                decision_id=decision_id,
            )


def link_decision_justified_by_evidence(
    decision_id: str,
    evidence_id: str,
    database: Optional[str] = None,
) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (d:Decision {id: $decision_id}), (e:Evidence {id: $evidence_id})
                MERGE (d)-[:JUSTIFIED_BY]->(e)
                """,
                decision_id=decision_id,
                evidence_id=evidence_id,
            )


def create_rule_category(category_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (c:OperationalRuleCategory {id: $id}) SET c += $props",
                id=category_id,
                props=_sanitize_props(payload),
            )


def create_operational_rule(rule_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    props.setdefault("name", props.get("title") or rule_id)
    props.setdefault("title", props["name"])
    props.setdefault("summary", props.get("description") or "Operational rule")
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (r:OperationalRule {id: $id}) SET r += $props",
                id=rule_id,
                props=_sanitize_props(props),
            )


def link_rule_to_category(rule_id: str, category_id: str, database: Optional[str] = None) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (r:OperationalRule {id: $rule_id}), (c:OperationalRuleCategory {id: $category_id})
                MERGE (r)-[:PART_OF]->(c)
                """,
                rule_id=rule_id,
                category_id=category_id,
            )


def query_rules_by_tags(tags: List[str], database: Optional[str] = None) -> List[Dict[str, Any]]:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            result = session.run(
                """
                MATCH (r:OperationalRule)
                WHERE coalesce(r.seed_source, '') STARTS WITH $seed_prefix
                  AND (r.tags IS NULL OR ANY(tag IN $tags WHERE tag IN r.tags))
                  AND (r.active IS NULL OR r.active = true)
                RETURN r
                ORDER BY r.priority ASC, r.name ASC
                """,
                seed_prefix=SEED_PREFIX,
                tags=tags,
            )
            return [dict(rec["r"]) for rec in result]


def link_decision_follows_rule(
    decision_id: str,
    rule_id: str,
    database: Optional[str] = None,
) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (d:Decision {id: $decision_id}), (r:OperationalRule {id: $rule_id})
                MERGE (d)-[:FOLLOWS]->(r)
                """,
                decision_id=decision_id,
                rule_id=rule_id,
            )


def create_zone(zone_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    props.setdefault("name", props.get("title") or zone_id)
    props.setdefault("title", props["name"])
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (z:Zone {id: $id}) SET z += $props",
                id=zone_id,
                props=_sanitize_props(props),
            )


def create_depot(depot_id: str, payload: Dict[str, Any], database: Optional[str] = None) -> None:
    props = dict(payload)
    props.setdefault("name", props.get("title") or depot_id)
    props.setdefault("title", props["name"])
    props.setdefault("summary", props.get("description") or "Operations depot")
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (d:Depot {id: $id}) SET d += $props",
                id=depot_id,
                props=_sanitize_props(props),
            )


def link_depot_to_zone(depot_id: str, zone_id: str, database: Optional[str] = None) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (d:Depot {id: $depot_id}), (z:Zone {id: $zone_id})
                MERGE (d)-[:SERVES]->(z)
                """,
                depot_id=depot_id,
                zone_id=zone_id,
            )


def _station_live_summary(station: Dict[str, Any], forecast: Dict[str, Any]) -> str:
    direction = str(forecast.get("historical_direction") or "unknown").title()
    return (
        "{zone} | bikes={bikes}/{capacity} | docks={docks} | deficit={deficit} | surplus={surplus} | "
        "90m flow={direction} | projected shortage={shortage}"
    ).format(
        zone=station.get("zone") or "Unknown zone",
        bikes=station.get("num_bikes_available", 0),
        capacity=station.get("capacity", 0),
        docks=station.get("num_docks_available", 0),
        deficit=station.get("bike_deficit", 0),
        surplus=station.get("bike_surplus", 0),
        direction=direction,
        shortage=forecast.get("projected_bike_shortage", 0),
    )


def sync_live_context_graph(
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    station_forecasts: Dict[str, Dict[str, Any]],
    database: Optional[str] = None,
) -> None:
    snapshot_id = "live-network-snapshot"
    snapshot_props = _sanitize_props(
        _add_display_fields(
            "NetworkSnapshot",
            snapshot_id,
            {
                "system_name": snapshot.get("system_name"),
                "snapshot_at": snapshot.get("snapshot_at"),
                "data_mode": snapshot.get("data_mode"),
                "station_count": snapshot.get("summary", {}).get("station_count"),
                "total_bikes_available": snapshot.get("summary", {}).get("total_bikes_available"),
                "total_docks_available": snapshot.get("summary", {}).get("total_docks_available"),
                "summary": "{stations} stations | {bikes} bikes | {docks} docks".format(
                    stations=snapshot.get("summary", {}).get("station_count", 0),
                    bikes=snapshot.get("summary", {}).get("total_bikes_available", 0),
                    docks=snapshot.get("summary", {}).get("total_docks_available", 0),
                ),
            },
        )
    )

    weather_id = "live-weather-snapshot"
    weather_props = _sanitize_props(
        _add_display_fields(
            "WeatherSnapshot",
            weather_id,
            {
                "headline": weather.get("headline"),
                "temperature_f": weather.get("temperature_f"),
                "alert_count": weather.get("alert_count"),
                "disruption_level": weather.get("disruption_level"),
                "fetched_at": weather.get("fetched_at"),
            },
        )
    )

    traffic_snapshot_id = "live-traffic-snapshot"
    traffic_props = _sanitize_props(
        _add_display_fields(
            "TrafficSnapshot",
            traffic_snapshot_id,
            {
                "provider": traffic_context.get("provider"),
                "data_mode": traffic_context.get("data_mode"),
                "fetched_at": traffic_context.get("fetched_at"),
                "event_count": traffic_context.get("event_count"),
                "metro_event_count": traffic_context.get("metro_event_count"),
                "severe_event_count": traffic_context.get("severe_event_count"),
                "summary": traffic_context.get("summary"),
            },
        )
    )

    time_context = demand_context.get("time_context", {})
    time_context_id = "live-time-context"
    time_props = _sanitize_props(
        _add_display_fields(
            "TimeContext",
            time_context_id,
            {
                "local_timestamp": time_context.get("local_timestamp"),
                "utc_timestamp": time_context.get("utc_timestamp"),
                "weekday_name": time_context.get("weekday_name"),
                "weekday_index": time_context.get("weekday_index"),
                "peak_label": time_context.get("peak_label"),
                "is_weekend": time_context.get("is_weekend"),
                "forecast_horizon_minutes": time_context.get("forecast_horizon_minutes"),
            },
        )
    )

    zone_rollups: Dict[str, Dict[str, Any]] = {}
    for station in snapshot.get("stations", []):
        zone_name = station.get("zone") or "Unknown"
        forecast = station_forecasts.get(station.get("station_id"), {})
        zone_bucket = zone_rollups.setdefault(
            zone_name,
            {
                "station_count": 0,
                "total_bikes": 0,
                "total_docks": 0,
                "bike_deficit": 0,
                "bike_surplus": 0,
                "projected_shortage": 0,
            },
        )
        zone_bucket["station_count"] += 1
        zone_bucket["total_bikes"] += int(station.get("num_bikes_available") or 0)
        zone_bucket["total_docks"] += int(station.get("num_docks_available") or 0)
        zone_bucket["bike_deficit"] += int(station.get("bike_deficit") or 0)
        zone_bucket["bike_surplus"] += int(station.get("bike_surplus") or 0)
        zone_bucket["projected_shortage"] += int(forecast.get("projected_bike_shortage") or 0)

    zone_rows: List[Dict[str, Any]] = []
    for zone_name, zone_bucket in zone_rollups.items():
        zone_id = "zone-" + re.sub(r"[^a-z0-9]+", "-", zone_name.lower()).strip("-")
        zone_rows.append(
            {
                "id": zone_id,
                "props": _sanitize_props(
                    _add_display_fields(
                        "Zone",
                        zone_id,
                        {
                            "name": zone_name,
                            "station_count": zone_bucket["station_count"],
                            "total_bikes_available": zone_bucket["total_bikes"],
                            "total_docks_available": zone_bucket["total_docks"],
                            "aggregate_bike_deficit": zone_bucket["bike_deficit"],
                            "aggregate_bike_surplus": zone_bucket["bike_surplus"],
                            "aggregate_projected_bike_shortage": zone_bucket["projected_shortage"],
                            "summary": "{stations} stations | bikes={bikes} | docks={docks} | live deficit={deficit} | projected shortage={shortage}".format(
                                stations=zone_bucket["station_count"],
                                bikes=zone_bucket["total_bikes"],
                                docks=zone_bucket["total_docks"],
                                deficit=zone_bucket["bike_deficit"],
                                shortage=zone_bucket["projected_shortage"],
                            ),
                        },
                    )
                ),
            }
        )

    station_rows: List[Dict[str, Any]] = []
    forecast_rows: List[Dict[str, Any]] = []
    for station in snapshot.get("stations", []):
        station_id = station.get("station_id")
        if not station_id:
            continue
        forecast = station_forecasts.get(station_id, {})
        zone_name = station.get("zone") or "Unknown"
        zone_id = "zone-" + re.sub(r"[^a-z0-9]+", "-", zone_name.lower()).strip("-")
        forecast_id = "live-forecast-" + station_id
        station_rows.append(
            {
                "id": station_id,
                "zone_id": zone_id,
                "props": _sanitize_props(
                    _add_display_fields(
                        "Station",
                        station_id,
                        {
                            "name": station.get("name"),
                            "short_name": station.get("short_name"),
                            "zone": zone_name,
                            "lat": station.get("lat"),
                            "lon": station.get("lon"),
                            "capacity": station.get("capacity"),
                            "num_bikes_available": station.get("num_bikes_available"),
                            "num_docks_available": station.get("num_docks_available"),
                            "num_ebikes_available": station.get("num_ebikes_available"),
                            "bike_fill_ratio": station.get("bike_fill_ratio"),
                            "dock_fill_ratio": station.get("dock_fill_ratio"),
                            "bike_deficit": station.get("bike_deficit"),
                            "bike_surplus": station.get("bike_surplus"),
                            "dock_deficit": station.get("dock_deficit"),
                            "is_renting": station.get("is_renting"),
                            "is_returning": station.get("is_returning"),
                            "live_snapshot_at": snapshot.get("snapshot_at"),
                            "live_data_mode": snapshot.get("data_mode"),
                            "projected_bikes_90m": forecast.get("projected_bikes_90m"),
                            "projected_docks_90m": forecast.get("projected_docks_90m"),
                            "projected_bike_shortage": forecast.get("projected_bike_shortage"),
                            "projected_dock_shortage": forecast.get("projected_dock_shortage"),
                            "historical_direction": forecast.get("historical_direction"),
                            "expected_pickups_90m": forecast.get("expected_pickups_90m"),
                            "expected_returns_90m": forecast.get("expected_returns_90m"),
                            "forecast_summary": forecast.get("forecast_summary"),
                            "summary": _station_live_summary(station, forecast),
                        },
                    )
                ),
            }
        )
        forecast_rows.append(
            {
                "id": forecast_id,
                "station_id": station_id,
                "props": _sanitize_props(
                    _add_display_fields(
                        "DemandForecast",
                        forecast_id,
                        {
                            "role": "current station",
                            "station_name": station.get("name"),
                            "zone": zone_name,
                            "profile_source": demand_context.get("profile_source"),
                            "data_mode": demand_context.get("data_mode"),
                            "peak_label": time_context.get("peak_label"),
                            **forecast,
                        },
                    )
                ),
            }
        )

    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (n:NetworkSnapshot {id: $id}) SET n += $props",
                id=snapshot_id,
                props=snapshot_props,
            )
            session.run(
                "MERGE (w:WeatherSnapshot {id: $id}) SET w += $props",
                id=weather_id,
                props=weather_props,
            )
            session.run(
                "MERGE (t:TrafficSnapshot {id: $id}) SET t += $props",
                id=traffic_snapshot_id,
                props=traffic_props,
            )
            session.run(
                "MERGE (tc:TimeContext {id: $id}) SET tc += $props",
                id=time_context_id,
                props=time_props,
            )
            session.run(
                """
                MATCH (snap:NetworkSnapshot {id: $snapshot_id})
                UNWIND $rows AS row
                MERGE (z:Zone {id: row.id})
                SET z += row.props
                MERGE (z)-[:REPORTED_IN]->(snap)
                """,
                snapshot_id=snapshot_id,
                rows=zone_rows,
            )
            session.run(
                """
                MATCH (snap:NetworkSnapshot {id: $snapshot_id})
                UNWIND $rows AS row
                MATCH (z:Zone {id: row.zone_id})
                MERGE (s:Station {id: row.id})
                SET s += row.props
                WITH snap, row, z, s
                OPTIONAL MATCH (s)-[old:IN_ZONE]->(oldZone:Zone)
                WHERE oldZone.id <> row.zone_id
                DELETE old
                WITH snap, z, s
                MERGE (s)-[:IN_ZONE]->(z)
                MERGE (s)-[:REPORTED_IN]->(snap)
                """,
                snapshot_id=snapshot_id,
                rows=station_rows,
            )
            session.run(
                """
                MATCH (tc:TimeContext {id: $time_context_id})
                UNWIND $rows AS row
                MATCH (s:Station {id: row.station_id})
                MERGE (f:DemandForecast {id: row.id})
                SET f += row.props
                MERGE (s)-[:HAS_CURRENT_FORECAST]->(f)
                MERGE (f)-[:PREDICTED_AT]->(tc)
                """,
                time_context_id=time_context_id,
                rows=forecast_rows,
            )


def query_graph_candidate_pairs(
    mentioned_station_ids: List[str],
    tags: List[str],
    target_limit: int = 8,
    pair_limit: int = 48,
    max_distance_miles: float = 4.5,
    target_station_ids: Optional[List[str]] = None,
    database: Optional[str] = None,
) -> List[Dict[str, Any]]:
    dock_relief_requested = "dock_pressure" in tags
    target_station_ids = [station_id for station_id in (target_station_ids or []) if station_id]
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            result = session.run(
                """
                MATCH (target:Station)-[:HAS_CURRENT_FORECAST]->(targetForecast:DemandForecast)
                WHERE coalesce(target.is_renting, true) = true
                  AND (
                    CASE
                        WHEN $dock_relief_requested THEN
                            coalesce(target.dock_deficit, 0) > 0
                            OR coalesce(targetForecast.projected_dock_shortage, 0) > 0
                        ELSE
                            coalesce(target.bike_deficit, 0) > 0
                            OR coalesce(targetForecast.projected_bike_shortage, 0) > 0
                    END
                  )
                  AND (
                    ($target_count > 0 AND target.id IN $target_ids)
                    OR ($target_count = 0 AND ($mentioned_count = 0 OR target.id IN $mentioned_ids))
                  )
                WITH target, targetForecast,
                     CASE
                        WHEN $dock_relief_requested THEN
                            (coalesce(target.dock_deficit, 0) * 2.4)
                            + (coalesce(targetForecast.projected_dock_shortage, 0) * 3.0)
                            + (coalesce(target.capacity, 0) * 0.03)
                        ELSE
                            (coalesce(target.bike_deficit, 0) * 2.4)
                            + (coalesce(targetForecast.projected_bike_shortage, 0) * 3.0)
                            + (coalesce(target.capacity, 0) * 0.03)
                     END AS target_priority
                ORDER BY target_priority DESC
                LIMIT $target_limit
                MATCH (source:Station)-[:HAS_CURRENT_FORECAST]->(sourceForecast:DemandForecast)
                WHERE source.id <> target.id
                  AND coalesce(source.is_renting, true) = true
                  AND point.distance(
                        point({latitude: source.lat, longitude: source.lon}),
                        point({latitude: target.lat, longitude: target.lon})
                      ) <= $max_distance_meters
                  AND (
                    CASE
                        WHEN $dock_relief_requested THEN
                            coalesce(source.num_docks_available, 0) > (coalesce(source.capacity, 0) * 0.20)
                            AND coalesce(sourceForecast.projected_dock_shortage, 0) = 0
                        ELSE
                            coalesce(source.bike_surplus, 0) > 0
                            OR coalesce(source.num_bikes_available, 0) > (coalesce(source.capacity, 0) * 0.45)
                    END
                  )
                  AND ($mentioned_count <= 1 OR source.id IN $mentioned_ids OR target.id IN $mentioned_ids)
                WITH target, targetForecast, target_priority, source, sourceForecast,
                     round(point.distance(
                        point({latitude: source.lat, longitude: source.lon}),
                        point({latitude: target.lat, longitude: target.lon})
                     ) / 1609.34, 3) AS distance_miles
                RETURN
                    source {
                        .id,
                        .name,
                        .short_name,
                        .zone,
                        .lat,
                        .lon,
                        .capacity,
                        .num_bikes_available,
                        .num_docks_available,
                        .num_ebikes_available,
                        .bike_fill_ratio,
                        .dock_fill_ratio,
                        .bike_deficit,
                        .bike_surplus,
                        .dock_deficit,
                        .summary
                    } AS source,
                    target {
                        .id,
                        .name,
                        .short_name,
                        .zone,
                        .lat,
                        .lon,
                        .capacity,
                        .num_bikes_available,
                        .num_docks_available,
                        .num_ebikes_available,
                        .bike_fill_ratio,
                        .dock_fill_ratio,
                        .bike_deficit,
                        .bike_surplus,
                        .dock_deficit,
                        .summary
                    } AS target,
                    sourceForecast {
                        .historical_direction,
                        .expected_pickups_90m,
                        .expected_returns_90m,
                        .projected_bikes_90m,
                        .projected_docks_90m,
                        .projected_bike_shortage,
                        .projected_dock_shortage,
                        .forecast_summary
                    } AS source_forecast,
                    targetForecast {
                        .historical_direction,
                        .expected_pickups_90m,
                        .expected_returns_90m,
                        .projected_bikes_90m,
                        .projected_docks_90m,
                        .projected_bike_shortage,
                        .projected_dock_shortage,
                        .forecast_summary
                    } AS target_forecast,
                    distance_miles,
                    round(target_priority, 2) AS target_priority
                ORDER BY target_priority DESC, distance_miles ASC, coalesce(source.bike_surplus, 0) DESC
                LIMIT $pair_limit
                """,
                mentioned_ids=mentioned_station_ids,
                mentioned_count=len(mentioned_station_ids),
                target_ids=target_station_ids,
                target_count=len(target_station_ids),
                dock_relief_requested=dock_relief_requested,
                target_limit=target_limit,
                pair_limit=pair_limit,
                max_distance_meters=max_distance_miles * 1609.34,
            )

            rows: List[Dict[str, Any]] = []
            for rec in result:
                source = dict(rec["source"])
                target = dict(rec["target"])
                source["station_id"] = source.pop("id", None)
                target["station_id"] = target.pop("id", None)
                rows.append(
                    {
                        "source": source,
                        "target": target,
                        "source_forecast": dict(rec["source_forecast"] or {}),
                        "target_forecast": dict(rec["target_forecast"] or {}),
                        "distance_miles": float(rec["distance_miles"] or 0.0),
                        "target_priority": float(rec["target_priority"] or 0.0),
                    }
                )
            return rows


def create_trace_node(
    label: str,
    node_id: str,
    payload: Dict[str, Any],
    database: Optional[str] = None,
) -> None:
    safe_label = "".join(ch for ch in label if ch.isalnum() or ch == "_")
    props = _add_display_fields(label, node_id, payload)
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                "MERGE (n:{label} {{id: $id}}) SET n += $props".format(label=safe_label),
                id=node_id,
                props=_sanitize_props(props),
            )


def link_trace_nodes(
    from_label: str,
    from_id: str,
    to_label: str,
    to_id: str,
    rel_type: str,
    rel_props: Optional[Dict[str, Any]] = None,
    database: Optional[str] = None,
) -> None:
    safe_from = "".join(ch for ch in from_label if ch.isalnum() or ch == "_")
    safe_to = "".join(ch for ch in to_label if ch.isalnum() or ch == "_")
    safe_rel = "".join(ch for ch in rel_type if ch.isalnum() or ch == "_")
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (a:{from_label} {{id: $from_id}}), (b:{to_label} {{id: $to_id}})
                MERGE (a)-[r:{rel_type}]->(b)
                SET r += $props
                """.format(from_label=safe_from, to_label=safe_to, rel_type=safe_rel),
                from_id=from_id,
                to_id=to_id,
                props=_sanitize_props(rel_props or {}),
            )


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def _keyword_similarity(query: str, candidate: str) -> float:
    query_tokens = set(_tokenize(query))
    candidate_tokens = set(_tokenize(candidate))
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = len(query_tokens & candidate_tokens)
    union = len(query_tokens | candidate_tokens)
    return overlap / union if union else 0.0


def _traffic_band(value: Any) -> str:
    count = int(value or 0)
    if count <= 0:
        return "none"
    if count <= 2:
        return "light"
    if count <= 5:
        return "moderate"
    return "heavy"


def _step_band(value: Any) -> str:
    count = int(value or 0)
    if count <= 0:
        return "monitor"
    if count == 1:
        return "single_step"
    return "multi_step"


def search_similar_decisions(
    query: str,
    top_k: int = 5,
    request_type: Optional[str] = None,
    source_zone: Optional[str] = None,
    target_zone: Optional[str] = None,
    peak_label: Optional[str] = None,
    selected_step_count: Optional[int] = None,
    traffic_event_count: Optional[int] = None,
    weather_disruption_level: Optional[str] = None,
    decision: Optional[str] = None,
    database: Optional[str] = None,
) -> List[Dict[str, Any]]:
    normalized_query = " ".join(_tokenize(query))
    query_mentions_vehicle = any(token in normalized_query for token in ("van", "truck", "vehicle"))
    target_traffic_band = _traffic_band(traffic_event_count)
    target_step_band = _step_band(selected_step_count)
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            result = session.run(
                """
                MATCH (d:Decision)
                WHERE """ + _decision_filter("d") + """
                RETURN d
                ORDER BY d.created_at DESC
                LIMIT 150
                """
            )
            ranked: List[Dict[str, Any]] = []
            seen = set()
            for rec in result:
                node = dict(rec["d"])
                normalized_prompt = " ".join(_tokenize(str(node.get("prompt", ""))))
                if normalized_prompt == normalized_query:
                    continue
                candidate_text = " ".join(
                    [
                        str(node.get("prompt", "")),
                        str(node.get("reasoning", "")),
                        str(node.get("assigned_vehicle", "")),
                    ]
                ).lower()
                if not query_mentions_vehicle and any(
                    token in candidate_text
                    for token in (
                        " large van",
                        " medium van",
                        " small van",
                        "assigned vehicle",
                        "vehicle capacity",
                    )
                ):
                    continue
                keyword_score = _keyword_similarity(
                    query,
                    " ".join(
                        [
                            str(node.get("prompt", "")),
                            str(node.get("reasoning", "")),
                            str(node.get("source_station", "")),
                            str(node.get("target_station", "")),
                            str(node.get("weather_headline", "")),
                            str(node.get("peak_label", "")),
                            str(node.get("weekday_name", "")),
                        ]
                    ),
                )
                structural_score = 0.0
                if request_type and node.get("intent_request_type") == request_type:
                    structural_score += 0.06
                if decision and node.get("decision") == decision:
                    structural_score += 0.04
                if source_zone and node.get("source_zone") == source_zone:
                    structural_score += 0.025
                if target_zone and node.get("target_zone") == target_zone:
                    structural_score += 0.04
                if peak_label and node.get("peak_label") == peak_label:
                    structural_score += 0.04
                if weather_disruption_level and node.get("weather_disruption_level") == weather_disruption_level:
                    structural_score += 0.025
                if target_traffic_band == _traffic_band(node.get("traffic_event_count")):
                    structural_score += 0.025
                if target_step_band == _step_band(node.get("plan_step_count")):
                    structural_score += 0.05
                elif target_step_band == "multi_step" and _step_band(node.get("plan_step_count")) == "single_step":
                    structural_score -= 0.02
                elif target_step_band == "single_step" and _step_band(node.get("plan_step_count")) == "multi_step":
                    structural_score -= 0.01

                similarity = (keyword_score * 0.7) + structural_score
                if similarity <= 0.025:
                    continue
                if node.get("demand_profile_source") == "citibike_trip_history_profile_builder":
                    similarity += 0.045
                if node.get("case_type") == "seed_mobility_case":
                    similarity -= 0.05
                if node.get("demand_data_mode") == "fallback":
                    similarity -= 0.03
                if node.get("intent_parse_status") == "heuristic_fallback":
                    similarity -= 0.02
                dedupe_key = (
                    node.get("decision"),
                    node.get("source_station"),
                    node.get("target_station"),
                    node.get("peak_label"),
                    node.get("weekday_name"),
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                node["similarity"] = round(similarity, 3)
                ranked.append(node)
            ranked.sort(key=lambda item: item["similarity"], reverse=True)
            return ranked[:top_k]


def persist_decision_trace_graph(
    decision_id: str,
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    selected_move: Dict[str, Any],
    candidate_moves: List[Dict[str, Any]],
    move_plan: List[Dict[str, Any]],
    intent_profile: Optional[Dict[str, Any]] = None,
    optimization_summary: Optional[Dict[str, Any]] = None,
    database: Optional[str] = None,
) -> None:
    snapshot_id = "{decision_id}-snapshot".format(decision_id=decision_id)
    create_trace_node(
        "NetworkSnapshot",
        snapshot_id,
        {
            "system_name": snapshot.get("system_name"),
            "snapshot_at": snapshot.get("snapshot_at"),
            "data_mode": snapshot.get("data_mode"),
            "station_count": snapshot.get("summary", {}).get("station_count"),
            "total_bikes_available": snapshot.get("summary", {}).get("total_bikes_available"),
            "total_docks_available": snapshot.get("summary", {}).get("total_docks_available"),
        },
        database=database,
    )
    link_trace_nodes("Decision", decision_id, "NetworkSnapshot", snapshot_id, "USED_SNAPSHOT", database=database)

    weather_id = "{decision_id}-weather".format(decision_id=decision_id)
    create_trace_node(
        "WeatherSnapshot",
        weather_id,
        {
            "headline": weather.get("headline"),
            "temperature_f": weather.get("temperature_f"),
            "alert_count": weather.get("alert_count"),
            "disruption_level": weather.get("disruption_level"),
            "fetched_at": weather.get("fetched_at"),
        },
        database=database,
    )
    link_trace_nodes("Decision", decision_id, "WeatherSnapshot", weather_id, "AFFECTED_BY", database=database)

    traffic_snapshot_id = "{decision_id}-traffic".format(decision_id=decision_id)
    create_trace_node(
        "TrafficSnapshot",
        traffic_snapshot_id,
        {
            "provider": traffic_context.get("provider"),
            "data_mode": traffic_context.get("data_mode"),
            "fetched_at": traffic_context.get("fetched_at"),
            "event_count": traffic_context.get("event_count"),
            "metro_event_count": traffic_context.get("metro_event_count"),
            "severe_event_count": traffic_context.get("severe_event_count"),
            "summary": traffic_context.get("summary"),
        },
        database=database,
    )
    link_trace_nodes("Decision", decision_id, "TrafficSnapshot", traffic_snapshot_id, "CONSIDERED_TRAFFIC", database=database)

    time_context = demand_context.get("time_context", {})
    time_context_id = "{decision_id}-time".format(decision_id=decision_id)
    create_trace_node(
        "TimeContext",
        time_context_id,
        {
            "local_timestamp": time_context.get("local_timestamp"),
            "utc_timestamp": time_context.get("utc_timestamp"),
            "weekday_name": time_context.get("weekday_name"),
            "weekday_index": time_context.get("weekday_index"),
            "peak_label": time_context.get("peak_label"),
            "is_weekend": time_context.get("is_weekend"),
            "forecast_horizon_minutes": time_context.get("forecast_horizon_minutes"),
        },
        database=database,
    )
    link_trace_nodes("Decision", decision_id, "TimeContext", time_context_id, "CONSIDERED_AT", database=database)

    if intent_profile:
        focus = intent_profile.get("focus") or {}
        priorities = intent_profile.get("priorities") or {}
        constraints = intent_profile.get("constraints") or {}
        intent_id = "{decision_id}-intent".format(decision_id=decision_id)
        priority_id = "{decision_id}-intent-priorities".format(decision_id=decision_id)
        constraint_id = "{decision_id}-intent-constraints".format(decision_id=decision_id)

        focus_summary_parts: List[str] = []
        if focus.get("zones"):
            focus_summary_parts.append("zones: " + ", ".join([str(item) for item in focus.get("zones", [])][:3]))
        if focus.get("stations"):
            focus_summary_parts.append(
                "stations: " + ", ".join([str(item) for item in focus.get("stations", [])][:4])
            )
        if focus.get("time_horizon_preference") and str(focus.get("time_horizon_preference")) != "system_default":
            focus_summary_parts.append("time horizon: " + str(focus.get("time_horizon_preference")))
        focus_summary = " | ".join(focus_summary_parts) if focus_summary_parts else "system-wide network scan"

        constraint_parts: List[str] = []
        if constraints.get("max_move_size_bikes") is not None:
            constraint_parts.append("max move {count} bikes".format(count=constraints.get("max_move_size_bikes")))
        if constraints.get("avoid_reusing_same_source"):
            constraint_parts.append("avoid reusing same source")
        if constraints.get("require_practical_distance"):
            constraint_parts.append("favor practical distance")
        if constraints.get("same_zone_preferred"):
            constraint_parts.append("prefer same-zone moves")
        constraint_summary = ", ".join(constraint_parts) if constraint_parts else "No explicit hard constraints"

        priority_summary = (
            "projected shortage={shortage}, source protection={source}, distance={distance}, traffic={traffic}"
        ).format(
            shortage=priorities.get("projected_shortage_weight", "medium"),
            source=priorities.get("source_protection_weight", "medium"),
            distance=priorities.get("distance_sensitivity", "medium"),
            traffic=priorities.get("traffic_sensitivity", "medium"),
        )

        create_trace_node(
            "IntentProfile",
            intent_id,
            {
                "request_type": intent_profile.get("request_type"),
                "plan_size_preference": intent_profile.get("plan_size_preference"),
                "must_rank_moves": intent_profile.get("must_rank_moves"),
                "explanation_style": intent_profile.get("explanation_style"),
                "parser_mode": intent_profile.get("parser_mode"),
                "raw_parser_success": intent_profile.get("raw_parser_success"),
                "focus_summary": focus_summary,
                "focus_zones": focus.get("zones") or [],
                "focus_stations": focus.get("stations") or [],
                "time_horizon_preference": focus.get("time_horizon_preference"),
            },
            database=database,
        )
        create_trace_node(
            "PriorityProfile",
            priority_id,
            {
                "projected_shortage_weight": priorities.get("projected_shortage_weight", "medium"),
                "source_protection_weight": priorities.get("source_protection_weight", "medium"),
                "distance_sensitivity": priorities.get("distance_sensitivity", "medium"),
                "traffic_sensitivity": priorities.get("traffic_sensitivity", "medium"),
                "priority_summary": priority_summary,
            },
            database=database,
        )
        create_trace_node(
            "ScenarioConstraint",
            constraint_id,
            {
                "max_move_size_bikes": constraints.get("max_move_size_bikes"),
                "avoid_reusing_same_source": constraints.get("avoid_reusing_same_source"),
                "require_practical_distance": constraints.get("require_practical_distance"),
                "same_zone_preferred": constraints.get("same_zone_preferred"),
                "constraint_summary": constraint_summary,
            },
            database=database,
        )
        link_trace_nodes("Decision", decision_id, "IntentProfile", intent_id, "BASED_ON_INTENT", database=database)
        link_trace_nodes("IntentProfile", intent_id, "PriorityProfile", priority_id, "PRIORITIZES", database=database)
        link_trace_nodes(
            "IntentProfile",
            intent_id,
            "ScenarioConstraint",
            constraint_id,
            "CONSTRAINED_BY",
            database=database,
        )

    optimization_summary = optimization_summary or {}
    optimization_id = "{decision_id}-optimization".format(decision_id=decision_id)
    create_trace_node(
        "OptimizationRun",
        optimization_id,
        {
            "plan_selection_mode": optimization_summary.get("plan_selection_mode", "optimization"),
            "selected_step_count": optimization_summary.get("selected_step_count", len(move_plan)),
            "objective_value": optimization_summary.get("objective_value", 0.0),
            "reason_plan_size_was_optimal": optimization_summary.get("reason_plan_size_was_optimal"),
            "marginal_value_of_next_move": optimization_summary.get("marginal_value_of_next_move", 0.0),
            "stopping_factor_count": len(optimization_summary.get("stopping_factors") or []),
        },
        database=database,
    )
    link_trace_nodes("Decision", decision_id, "OptimizationRun", optimization_id, "USED_OPTIMIZER", database=database)

    for idx, constraint_name in enumerate(optimization_summary.get("binding_constraints") or [], start=1):
        constraint_id = "{decision_id}-binding-{idx}".format(decision_id=decision_id, idx=idx)
        count = int((optimization_summary.get("rejection_counts") or {}).get(
            next(
                (
                    key
                    for key, value in {
                        "duplicate_pair": "candidate already selected",
                        "missing_state": "missing live state for source or target",
                        "no_bikes_requested": "candidate move has no useful volume",
                        "duplicate_target": "target already covered by the selected plan",
                        "source_reuse_constraint": "source reuse constraint would be violated",
                        "source_reserve_constraint": "source would drop below its reserve threshold",
                        "target_absorption_constraint": "target cannot absorb more bikes safely",
                        "low_remaining_need": "remaining target need is too small",
                        "move_limit_constraint": "request move-size limit blocks the move",
                        "low_marginal_value": "marginal value is too low after costs and overlap",
                    }.items()
                    if value == constraint_name
                ),
                "",
            ),
            0,
        ))
        create_trace_node(
            "BindingConstraint",
            constraint_id,
            {"constraint_name": constraint_name, "count": count},
            database=database,
        )
        link_trace_nodes(
            "OptimizationRun",
            optimization_id,
            "BindingConstraint",
            constraint_id,
            "BOUND_BY",
            rel_props={"count": count},
            database=database,
        )

    marginal_id = "{decision_id}-marginal-decision".format(decision_id=decision_id)
    next_best_rejected_move = optimization_summary.get("next_best_rejected_move") or {}
    marginal_summary = optimization_summary.get("reason_plan_size_was_optimal") or "No marginal explanation available."
    if optimization_summary.get("stopping_factors"):
        marginal_summary += " Stopping factors: " + ", ".join(optimization_summary.get("stopping_factors") or [])
    create_trace_node(
        "MarginalDecision",
        marginal_id,
        {
            "selected_step_count": optimization_summary.get("selected_step_count", len(move_plan)),
            "marginal_value_of_next_move": optimization_summary.get("marginal_value_of_next_move", 0.0),
            "reason_name": optimization_summary.get("reason_plan_size_was_optimal"),
            "summary": marginal_summary,
            "next_source_station": next_best_rejected_move.get("source_station"),
            "next_target_station": next_best_rejected_move.get("target_station"),
        },
        database=database,
    )
    link_trace_nodes("OptimizationRun", optimization_id, "MarginalDecision", marginal_id, "STOPPED_FOR", database=database)

    candidate_limit = max(6, len(move_plan) + 4)
    station_map: Dict[str, Dict[str, Any]] = {}
    for move in candidate_moves[:candidate_limit]:
        for key in ("source_station_data", "target_station_data"):
            station = move.get(key)
            if station and station.get("station_id"):
                station_map[station["station_id"]] = station
    for move in move_plan:
        for key in ("source_station_data", "target_station_data"):
            station = move.get(key)
            if station and station.get("station_id"):
                station_map[station["station_id"]] = station

    for station_id, station in station_map.items():
        zone_id = "zone-" + re.sub(r"[^a-z0-9]+", "-", station["zone"].lower()).strip("-")
        create_trace_node(
            "Station",
            station_id,
            {
                "name": station.get("name"),
                "zone": station.get("zone"),
                "lat": station.get("lat"),
                "lon": station.get("lon"),
                "capacity": station.get("capacity"),
                "num_bikes_available": station.get("num_bikes_available"),
                "num_docks_available": station.get("num_docks_available"),
                "bike_fill_ratio": station.get("bike_fill_ratio"),
                "dock_fill_ratio": station.get("dock_fill_ratio"),
            },
            database=database,
        )
        create_trace_node("Zone", zone_id, {"name": station["zone"]}, database=database)
        driver = _get_driver()
        with driver:
            session = driver.session(database=database) if database else driver.session()
            with session:
                session.run(
                    """
                    MATCH (s:Station {id: $station_id}), (z:Zone {id: $zone_id})
                    OPTIONAL MATCH (s)-[old:IN_ZONE]->(oldZone:Zone)
                    WHERE oldZone.id <> $zone_id
                    DELETE old
                    MERGE (s)-[:IN_ZONE]->(z)
                    """,
                    station_id=station_id,
                    zone_id=zone_id,
                )
        link_trace_nodes("Station", station_id, "NetworkSnapshot", snapshot_id, "REPORTED_IN", database=database)

    plan_pair_to_step = {}
    for step in move_plan:
        plan_pair_to_step[
            (
                step.get("source_station_id"),
                step.get("target_station_id"),
                step.get("recommended_action"),
            )
        ] = int(step.get("plan_step_number") or 0)

    move_option_ids: Dict[tuple, str] = {}
    move_option_name_ids: Dict[tuple, str] = {}
    for rank, move in enumerate(candidate_moves[:candidate_limit], start=1):
        move_id = "{decision_id}-move-{rank}".format(decision_id=decision_id, rank=rank)
        pair_key = (
            move.get("source_station_id"),
            move.get("target_station_id"),
            move.get("recommended_action"),
        )
        name_pair_key = (
            move.get("source_station"),
            move.get("target_station"),
            move.get("recommended_action"),
        )
        move_option_ids[pair_key] = move_id
        move_option_name_ids[name_pair_key] = move_id
        create_trace_node(
            "MoveOption",
            move_id,
            {
                "recommended_action": move.get("recommended_action"),
                "source_station": move.get("source_station"),
                "target_station": move.get("target_station"),
                "bikes_to_move": move.get("bikes_to_move"),
                "travel_distance_miles": move.get("travel_distance_miles"),
                "travel_time_minutes": move.get("travel_time_minutes"),
                "traffic_delay_minutes": move.get("traffic_delay_minutes"),
                "traffic_event_count": move.get("traffic_event_count"),
                "traffic_summary": move.get("traffic_summary"),
                "benefit_score": move.get("benefit_score"),
                "rank": rank,
                "selected_for_plan": pair_key in plan_pair_to_step,
                "plan_step_number": plan_pair_to_step.get(pair_key),
            },
            database=database,
        )
        link_trace_nodes(
            "Decision",
            decision_id,
            "MoveOption",
            move_id,
            "CONSIDERED",
            rel_props={
                "rank": rank,
                "selected": rank == 1,
                "selected_for_plan": pair_key in plan_pair_to_step,
                "plan_step_number": plan_pair_to_step.get(pair_key),
            },
            database=database,
        )
        if move.get("source_station_id"):
            link_trace_nodes("MoveOption", move_id, "Station", move["source_station_id"], "FROM", database=database)
        if move.get("target_station_id"):
            link_trace_nodes("MoveOption", move_id, "Station", move["target_station_id"], "TO", database=database)
        if rank == 1:
            for event_rank, event in enumerate(move.get("traffic_events", [])[:3], start=1):
                event_id = "{decision_id}-traffic-event-{rank}".format(decision_id=decision_id, rank=event_rank)
                create_trace_node(
                    "TrafficEvent",
                    event_id,
                    {
                        "roadway_name": event.get("roadway_name"),
                        "event_type": event.get("event_type"),
                        "severity": event.get("severity"),
                        "county": event.get("county"),
                        "description": event.get("description"),
                        "comment": event.get("comment"),
                        "latitude": event.get("latitude"),
                        "longitude": event.get("longitude"),
                        "is_full_closure": event.get("is_full_closure"),
                        "corridor_impact_score": event.get("corridor_impact_score"),
                        "distance_to_corridor_miles": event.get("distance_to_corridor_miles"),
                    },
                    database=database,
                )
                link_trace_nodes("Decision", decision_id, "TrafficEvent", event_id, "CONSTRAINED_BY", database=database)
                link_trace_nodes("MoveOption", move_id, "TrafficEvent", event_id, "IMPACTED_BY", database=database)
                link_trace_nodes("TrafficEvent", event_id, "TrafficSnapshot", traffic_snapshot_id, "REPORTED_IN", database=database)

    if move_plan:
        plan_id = "{decision_id}-plan".format(decision_id=decision_id)
        create_trace_node(
            "MovePlan",
            plan_id,
            {
                "step_count": len(move_plan),
                "total_bikes": sum(int(step.get("bikes_to_move") or 0) for step in move_plan),
                "total_distance_miles": round(sum(float(step.get("travel_distance_miles") or 0.0) for step in move_plan), 2),
                "total_travel_minutes": sum(int(step.get("travel_time_minutes") or 0) for step in move_plan),
                "distinct_target_count": len({step.get("target_station_id") for step in move_plan if step.get("target_station_id")}),
            },
            database=database,
        )
        link_trace_nodes("Decision", decision_id, "MovePlan", plan_id, "RECOMMENDS_PLAN", database=database)

        for step in move_plan:
            step_number = int(step.get("plan_step_number") or 0)
            step_id = "{decision_id}-plan-step-{step_number}".format(
                decision_id=decision_id,
                step_number=step_number,
            )
            create_trace_node(
                "PlanStep",
                step_id,
                {
                    "step_number": step_number,
                    "recommended_action": step.get("recommended_action"),
                    "source_station": step.get("source_station"),
                    "target_station": step.get("target_station"),
                    "source_zone": step.get("source_zone"),
                    "target_zone": step.get("target_zone"),
                    "bikes_to_move": step.get("bikes_to_move"),
                    "travel_distance_miles": step.get("travel_distance_miles"),
                    "travel_time_minutes": step.get("travel_time_minutes"),
                    "traffic_delay_minutes": step.get("traffic_delay_minutes"),
                    "plan_adjusted_score": step.get("plan_adjusted_score", step.get("benefit_score")),
                },
                database=database,
            )
            link_trace_nodes(
                "MovePlan",
                plan_id,
                "PlanStep",
                step_id,
                "CONTAINS_STEP",
                rel_props={"step_number": step_number},
                database=database,
            )
            if step.get("source_station_id"):
                link_trace_nodes("PlanStep", step_id, "Station", step["source_station_id"], "FROM", database=database)
            if step.get("target_station_id"):
                link_trace_nodes("PlanStep", step_id, "Station", step["target_station_id"], "TO", database=database)
            pair_key = (
                step.get("source_station_id"),
                step.get("target_station_id"),
                step.get("recommended_action"),
            )
            if pair_key in move_option_ids:
                link_trace_nodes("PlanStep", step_id, "MoveOption", move_option_ids[pair_key], "DERIVED_FROM", database=database)

    next_best_rejected_move = optimization_summary.get("next_best_rejected_move") or {}
    rejected_pair = (
        next_best_rejected_move.get("source_station"),
        next_best_rejected_move.get("target_station"),
        next_best_rejected_move.get("recommended_action"),
    )
    if next_best_rejected_move:
        for idx, factor in enumerate(optimization_summary.get("stopping_factors") or [], start=1):
            rejected_id = "{decision_id}-rejected-{idx}".format(decision_id=decision_id, idx=idx)
            count = int(
                sum(
                    value
                    for key, value in (optimization_summary.get("rejection_counts") or {}).items()
                    if factor.lower() in str(key).replace("_", " ")
                    or factor.lower() in str(value).replace("_", " ")
                )
            )
            create_trace_node(
                "RejectedMoveReason",
                rejected_id,
                {"reason_name": factor, "count": count},
                database=database,
            )
            link_trace_nodes(
                "OptimizationRun",
                optimization_id,
                "RejectedMoveReason",
                rejected_id,
                "STOPPED_FOR",
                database=database,
            )
            if rejected_pair in move_option_name_ids:
                link_trace_nodes(
                    "MoveOption",
                    move_option_name_ids[rejected_pair],
                    "RejectedMoveReason",
                    rejected_id,
                    "REJECTED_FOR",
                    database=database,
                )

    if selected_move.get("source_station_id"):
        link_trace_nodes("Decision", decision_id, "Station", selected_move["source_station_id"], "USES_SOURCE", database=database)
    if selected_move.get("target_station_id"):
        link_trace_nodes("Decision", decision_id, "Station", selected_move["target_station_id"], "PROTECTS_TARGET", database=database)

    forecast_specs = [
        (
            "source",
            selected_move.get("source_station_id"),
            selected_move.get("source_station"),
            selected_move.get("source_zone"),
            {
                "historical_direction": selected_move.get("source_historical_direction"),
                "expected_pickups_90m": selected_move.get("source_expected_pickups_90m"),
                "expected_returns_90m": selected_move.get("source_expected_returns_90m"),
                "projected_bikes_90m": selected_move.get("source_projected_bikes_90m"),
                "projected_docks_90m": selected_move.get("source_projected_docks_90m"),
                "projected_bike_shortage": selected_move.get("source_projected_bike_shortage"),
                "projected_dock_shortage": selected_move.get("source_projected_dock_shortage"),
                "forecast_summary": selected_move.get("source_forecast_summary"),
            },
        ),
        (
            "target",
            selected_move.get("target_station_id"),
            selected_move.get("target_station"),
            selected_move.get("target_zone"),
            {
                "historical_direction": selected_move.get("target_historical_direction"),
                "expected_pickups_90m": selected_move.get("target_expected_pickups_90m"),
                "expected_returns_90m": selected_move.get("target_expected_returns_90m"),
                "projected_bikes_90m": selected_move.get("target_projected_bikes_90m"),
                "projected_docks_90m": selected_move.get("target_projected_docks_90m"),
                "projected_bike_shortage": selected_move.get("target_projected_bike_shortage"),
                "projected_dock_shortage": selected_move.get("target_projected_dock_shortage"),
                "forecast_summary": selected_move.get("target_forecast_summary"),
            },
        ),
    ]
    for role, station_id, station_name, zone_name, forecast_payload in forecast_specs:
        if not station_id:
            continue
        forecast_id = "{decision_id}-{role}-forecast".format(decision_id=decision_id, role=role)
        create_trace_node(
            "DemandForecast",
            forecast_id,
            {
                "role": role,
                "station_name": station_name,
                "zone": zone_name,
                "profile_source": demand_context.get("profile_source"),
                "data_mode": demand_context.get("data_mode"),
                "peak_label": time_context.get("peak_label"),
                **forecast_payload,
            },
            database=database,
        )
        link_trace_nodes("Decision", decision_id, "DemandForecast", forecast_id, "CONSIDERED_FORECAST", database=database)
        link_trace_nodes("DemandForecast", forecast_id, "TimeContext", time_context_id, "PREDICTED_AT", database=database)
        link_trace_nodes("DemandForecast", forecast_id, "Station", station_id, "FOR_STATION", database=database)


def backfill_display_names(database: Optional[str] = None) -> None:
    driver = _get_driver()
    with driver:
        session = driver.session(database=database) if database else driver.session()
        with session:
            session.run(
                """
                MATCH (d:Decision)
                WHERE """ + _decision_filter("d") + """
                SET d.name = coalesce(
                    d.name,
                    CASE
                        WHEN d.source_station IS NOT NULL AND d.target_station IS NOT NULL
                            THEN toUpper(coalesce(d.decision, 'DECISION')) + ': ' + d.source_station + ' -> ' + d.target_station
                        WHEN d.prompt IS NOT NULL AND trim(d.prompt) <> ''
                            THEN toUpper(coalesce(d.decision, 'DECISION')) + ': ' + substring(d.prompt, 0, 88)
                        ELSE toUpper(coalesce(d.decision, 'DECISION'))
                    END
                ),
                d.title = coalesce(
                    d.title,
                    CASE
                        WHEN d.source_station IS NOT NULL AND d.target_station IS NOT NULL
                            THEN toUpper(coalesce(d.decision, 'DECISION')) + ': ' + d.source_station + ' -> ' + d.target_station
                        WHEN d.prompt IS NOT NULL AND trim(d.prompt) <> ''
                            THEN toUpper(coalesce(d.decision, 'DECISION')) + ': ' + substring(d.prompt, 0, 88)
                        ELSE toUpper(coalesce(d.decision, 'DECISION'))
                    END
                ),
                d.summary = coalesce(d.summary, substring(coalesce(d.reasoning, ''), 0, 220))
                """
            )
            session.run(
                """
                MATCH (m:MoveOption)
                SET m.name = coalesce(
                    m.name,
                    'Option #' + toString(coalesce(m.rank, 0)) + ': ' +
                    coalesce(m.recommended_action, 'MOVE') + ' ' +
                    coalesce(m.source_station, 'Unknown source') + ' -> ' +
                    coalesce(m.target_station, 'Unknown target')
                ),
                m.title = coalesce(
                    m.title,
                    'Option #' + toString(coalesce(m.rank, 0)) + ': ' +
                    coalesce(m.recommended_action, 'MOVE') + ' ' +
                    coalesce(m.source_station, 'Unknown source') + ' -> ' +
                    coalesce(m.target_station, 'Unknown target')
                ),
                m.summary = coalesce(
                    m.summary,
                    toString(coalesce(m.bikes_to_move, 0)) + ' bikes | ' +
                    toString(coalesce(m.travel_distance_miles, 0.0)) + ' mi | ' +
                    toString(coalesce(m.travel_time_minutes, 0)) + ' min | score ' +
                    toString(coalesce(m.benefit_score, 0.0))
                )
                """
            )
            session.run(
                """
                MATCH (n:NetworkSnapshot)
                SET n.name = coalesce(
                    n.name,
                    'Snapshot: ' + coalesce(n.system_name, 'Network') + ' @ ' + coalesce(n.snapshot_at, 'unknown time')
                ),
                n.title = coalesce(
                    n.title,
                    'Snapshot: ' + coalesce(n.system_name, 'Network') + ' @ ' + coalesce(n.snapshot_at, 'unknown time')
                ),
                n.summary = coalesce(
                    n.summary,
                    toString(coalesce(n.station_count, 0)) + ' stations | ' +
                    toString(coalesce(n.total_bikes_available, 0)) + ' bikes | ' +
                    toString(coalesce(n.total_docks_available, 0)) + ' docks'
                )
                """
            )
            session.run(
                """
                MATCH (w:WeatherSnapshot)
                SET w.name = coalesce(w.name, 'Weather: ' + coalesce(w.headline, 'current conditions')),
                w.title = coalesce(w.title, 'Weather: ' + coalesce(w.headline, 'current conditions')),
                w.summary = coalesce(
                    w.summary,
                    coalesce(w.headline, 'current conditions') + ' | alerts=' +
                    toString(coalesce(w.alert_count, 0)) + ' | disruption=' +
                    coalesce(w.disruption_level, 'unknown')
                )
                """
            )
            session.run(
                """
                MATCH (s:Station)
                SET s.name = coalesce(s.name, s.id),
                s.title = coalesce(s.title, coalesce(s.name, s.id)),
                s.summary = coalesce(
                    s.summary,
                    coalesce(s.zone, 'Unknown zone') + ' | bikes=' +
                    toString(coalesce(s.num_bikes_available, 0)) + '/' +
                    toString(coalesce(s.capacity, 0)) + ' | docks=' +
                    toString(coalesce(s.num_docks_available, 0)) + ' | deficit=' +
                    toString(coalesce(s.bike_deficit, 0)) + ' | projected shortage=' +
                    toString(coalesce(s.projected_bike_shortage, 0))
                )
                """
            )
            session.run(
                """
                MATCH (f:DemandForecast)
                SET f.name = coalesce(
                    f.name,
                    coalesce(f.role, 'Forecast') + ': ' + coalesce(f.station_name, 'Unknown station')
                ),
                f.title = coalesce(
                    f.title,
                    coalesce(f.role, 'Forecast') + ': ' + coalesce(f.station_name, 'Unknown station')
                ),
                f.summary = coalesce(
                    f.summary,
                    coalesce(f.historical_direction, 'unknown flow') + ' | pickups=' +
                    toString(coalesce(f.expected_pickups_90m, 0)) + ' | returns=' +
                    toString(coalesce(f.expected_returns_90m, 0)) + ' | bike shortfall=' +
                    toString(coalesce(f.projected_bike_shortage, 0))
                )
                """
            )
            session.run(
                """
                MATCH (t:TimeContext)
                SET t.name = coalesce(
                    t.name,
                    'Time Window: ' + replace(coalesce(t.peak_label, 'current'), '_', ' ')
                ),
                t.title = coalesce(
                    t.title,
                    'Time Window: ' + replace(coalesce(t.peak_label, 'current'), '_', ' ')
                ),
                t.summary = coalesce(
                    t.summary,
                    coalesce(t.local_timestamp, 'unknown time') + ' | ' +
                    coalesce(t.weekday_name, 'unknown day') + ' | horizon=' +
                    toString(coalesce(t.forecast_horizon_minutes, 0)) + 'm'
                )
                """
            )
            session.run(
                """
                MATCH (r:OperationalRule)
                SET r.name = coalesce(r.name, r.id),
                r.title = coalesce(r.title, coalesce(r.name, r.id)),
                r.summary = coalesce(r.summary, coalesce(r.description, 'Operational rule'))
                """
            )
            session.run(
                """
                MATCH (c:OperationalRuleCategory)
                SET c.name = coalesce(c.name, c.id),
                c.title = coalesce(c.title, coalesce(c.name, c.id))
                """
            )
            session.run(
                """
                MATCH (d:Depot)
                SET d.name = coalesce(d.name, d.id),
                d.title = coalesce(d.title, coalesce(d.name, d.id)),
                d.summary = coalesce(d.summary, coalesce(d.description, 'Operations depot'))
                """
            )
            session.run(
                """
                MATCH (z:Zone)
                SET z.name = coalesce(z.name, z.id),
                z.title = coalesce(z.title, coalesce(z.name, z.id))
                """
            )
            session.run(
                """
                MATCH (a:Actor)
                SET a.name = coalesce(a.name, a.id),
                a.title = coalesce(a.title, coalesce(a.name, a.id))
                """
            )
            session.run(
                """
                MATCH (e:Evidence)
                SET e.name = coalesce(e.name, 'Evidence: ' + substring(coalesce(e.description, e.id), 0, 80)),
                e.title = coalesce(e.title, coalesce(e.name, e.id))
                """
            )
            session.run(
                """
                MATCH (s:Station)
                WHERE s.zone IS NOT NULL AND trim(s.zone) <> ''
                MERGE (z:Zone {name: s.zone})
                SET z.title = coalesce(z.title, z.name)
                WITH s, z
                OPTIONAL MATCH (s)-[old:IN_ZONE]->(other:Zone)
                WHERE other.name <> z.name
                DELETE old
                MERGE (s)-[:IN_ZONE]->(z)
                """
            )
