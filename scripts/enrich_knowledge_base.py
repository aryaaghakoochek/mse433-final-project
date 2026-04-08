"""
Enrich Knowledge Base (Mobility Rebalancing)

Adds zone, depot, and seeded precedent data for the bike-share rebalancing DSS.
"""

from datetime import datetime, timezone

from services.graph import (
    create_decision,
    create_depot,
    create_zone,
    create_actor,
    link_actor_made_decision,
    link_depot_to_zone,
)

SEED_SOURCE = "mobility_rebalancing_v1"


ZONES = [
    {"id": "zone-lower-manhattan", "name": "Lower Manhattan", "priority_profile": "commuter_core"},
    {"id": "zone-midtown-core", "name": "Midtown / Manhattan Core", "priority_profile": "high_turnover"},
    {"id": "zone-brooklyn-core", "name": "Brooklyn Core", "priority_profile": "commuter_residential_mix"},
    {"id": "zone-queens-lic", "name": "Queens / LIC", "priority_profile": "growing_commuter_spine"},
    {"id": "zone-jersey-waterfront", "name": "Jersey Waterfront", "priority_profile": "cross_hudson_commute"},
    {"id": "zone-upper-bx", "name": "Upper Manhattan / Bronx", "priority_profile": "coverage_sensitive"},
]

DEPOTS = [
    {"id": "depot-west-43", "name": "West 43rd Rebalancing Depot", "zone_id": "zone-midtown-core", "truck_count": 4},
    {"id": "depot-navy-yard", "name": "Brooklyn Navy Yard Rebalancing Depot", "zone_id": "zone-brooklyn-core", "truck_count": 3},
    {"id": "depot-lic", "name": "LIC Rebalancing Depot", "zone_id": "zone-queens-lic", "truck_count": 2},
]

SEEDED_DECISIONS = [
    {
        "id": "dec-seed-fidi-rush-hour",
        "prompt": "Morning rush is building and stations around the Financial District are close to empty while Union Square still has bike surplus. Recommend the next rebalance move.",
        "decision": "REBALANCE_NOW",
        "confidence": 0.91,
        "reasoning": "The target stations in Lower Manhattan are below the service floor and the surplus source is close enough to justify an immediate truck move before the commuter window worsens.",
        "source_station": "E 17 St & Broadway",
        "target_station": "Broad St & Bridge St",
        "source_zone": "Midtown / Manhattan Core",
        "target_zone": "Lower Manhattan",
        "bikes_to_move": 10,
        "travel_distance_miles": 2.4,
        "travel_time_minutes": 18,
        "weather_headline": "Clear morning commute",
        "peak_label": "morning_peak",
        "weekday_name": "Tuesday",
        "decision_domain": "bike_share_rebalancing",
        "case_type": "seed_mobility_case",
        "seed_source": SEED_SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(),
    },
    {
        "id": "dec-seed-rain-monitor",
        "prompt": "Rain is expected within the hour, but station balances are only mildly skewed across Midtown. Should operations move bikes now or monitor?",
        "decision": "MONITOR",
        "confidence": 0.84,
        "reasoning": "The network imbalance is not yet severe enough to justify unnecessary truck churn, so monitoring is better than forcing a marginal move.",
        "source_station": "W 43 St & 6 Ave",
        "target_station": "8 Ave & W 31 St",
        "source_zone": "Midtown / Manhattan Core",
        "target_zone": "Midtown / Manhattan Core",
        "bikes_to_move": 0,
        "travel_distance_miles": 1.1,
        "travel_time_minutes": 12,
        "weather_headline": "Light rain arriving soon",
        "peak_label": "shoulder",
        "weekday_name": "Wednesday",
        "decision_domain": "bike_share_rebalancing",
        "case_type": "seed_mobility_case",
        "seed_source": SEED_SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(),
    },
    {
        "id": "dec-seed-brooklyn-dock-pressure",
        "prompt": "A Brooklyn station cluster is near dock overflow while LIC has spare dock capacity and moderate bike supply. Recommend whether to relieve dock pressure now.",
        "decision": "PROTECT_DOCKS",
        "confidence": 0.88,
        "reasoning": "Dock overflow creates immediate service failure risk, so the best action is to draw down the overfull station before returns are blocked.",
        "source_station": "Old Fulton St",
        "target_station": "Queens Plaza North",
        "source_zone": "Brooklyn Core",
        "target_zone": "Queens / LIC",
        "bikes_to_move": 8,
        "travel_distance_miles": 2.8,
        "travel_time_minutes": 22,
        "weather_headline": "Dry with normal conditions",
        "peak_label": "midday",
        "weekday_name": "Thursday",
        "decision_domain": "bike_share_rebalancing",
        "case_type": "seed_mobility_case",
        "seed_source": SEED_SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(),
    },
]


def seed_network_context():
    print("Creating mobility zones...")
    for zone in ZONES:
        payload = dict(zone)
        payload["seed_source"] = SEED_SOURCE
        create_zone(zone["id"], payload)

    print("Creating rebalancing depots...")
    for depot in DEPOTS:
        payload = dict(depot)
        payload["seed_source"] = SEED_SOURCE
        create_depot(depot["id"], payload)
        link_depot_to_zone(depot["id"], depot["zone_id"])


def seed_precedents():
    print("Creating seeded mobility precedent decisions...")
    create_actor(
        "ops-control-seed",
        {
            "name": "Mobility Control Tower",
            "role": "system_seed_actor",
            "seed_source": SEED_SOURCE,
        },
    )
    for decision in SEEDED_DECISIONS:
        create_decision(decision["id"], decision)
        link_actor_made_decision("ops-control-seed", decision["id"])


if __name__ == "__main__":
    seed_network_context()
    seed_precedents()
    print("Mobility enrichment complete.")
