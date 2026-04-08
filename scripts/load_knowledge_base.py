"""
Load Knowledge Base (Mobility Rebalancing)

This script clears the old demo domain and seeds operational rule categories
and rules for a bike-share rebalancing decision support system.
"""

from services.graph import (
    _get_driver,
    create_operational_rule,
    create_rule_category,
    link_rule_to_category,
)

SEED_SOURCE = "mobility_rebalancing_v1"


RULE_CATEGORIES = [
    {
        "id": "cat-service-balance",
        "name": "Service Balance",
        "description": "Rules for preventing stockouts and keeping bikes available at critical stations.",
    },
    {
        "id": "cat-dock-pressure",
        "name": "Dock Pressure",
        "description": "Rules for avoiding overflow at stations with too few open docks.",
    },
    {
        "id": "cat-weather-events",
        "name": "Weather and Event Response",
        "description": "Rules that adjust urgency when rain, wind, or special events shift near-term demand.",
    },
    {
        "id": "cat-time-series-demand",
        "name": "Historical Demand Patterns",
        "description": "Rules that cross-check the live snapshot against expected demand by zone, time of day, and weekday/weekend pattern.",
    },
    {
        "id": "cat-truck-ops",
        "name": "Truck Operations",
        "description": "Rules for move size, travel radius, and practical rebalancing constraints.",
    },
    {
        "id": "cat-equity-ebike",
        "name": "Equity and E-Bike Protection",
        "description": "Rules for zone coverage and preserving electric-bike availability where needed.",
    },
]


RULES = [
    (
        "rule-protect-empty-commuter-stations",
        "cat-service-balance",
        {
            "name": "Protect Empty Commuter Stations",
            "description": "Stations below the minimum bike threshold should be prioritized when capacity and travel time make intervention practical.",
            "priority": 1,
            "tags": ["stockout", "commuter", "rebalancing", "availability"],
            "minimum_bike_fill_ratio": 0.15,
            "active": True,
        },
    ),
    (
        "rule-avoid-dock-overflow",
        "cat-dock-pressure",
        {
            "name": "Avoid Dock Overflow",
            "description": "Stations with very low dock availability should be relieved before they become unable to accept returns.",
            "priority": 1,
            "tags": ["dock_pressure", "overflow", "return_capacity"],
            "minimum_dock_fill_ratio": 0.12,
            "active": True,
        },
    ),
    (
        "rule-nearby-surplus-first",
        "cat-truck-ops",
        {
            "name": "Nearby Surplus First",
            "description": "Prefer surplus stations within a practical truck radius before recommending longer repositioning moves.",
            "priority": 2,
            "tags": ["distance", "travel_time", "truck_radius", "rebalancing"],
            "max_preferred_distance_miles": 3.5,
            "active": True,
        },
    ),
    (
        "rule-rain-surge-preposition",
        "cat-weather-events",
        {
            "name": "Rain Surge Pre-Positioning",
            "description": "If disruptive weather is imminent, bias moves toward stations likely to experience sharp short-term demand changes.",
            "priority": 2,
            "tags": ["weather", "rain", "surge", "urgency"],
            "active": True,
        },
    ),
    (
        "rule-protect-forecasted-drain-zones",
        "cat-time-series-demand",
        {
            "name": "Protect Forecasted Drain Zones",
            "description": "When a zone is historically draining at the current hour, weight projected shortage more heavily than the raw live snapshot alone.",
            "priority": 1,
            "tags": ["rebalancing", "historical_demand", "time_series", "availability", "commuter"],
            "active": True,
        },
    ),
    (
        "rule-preserve-source-for-next-wave",
        "cat-time-series-demand",
        {
            "name": "Preserve Source for Next Wave",
            "description": "Do not overdraw a source station if the next forecast window suggests it will soon face its own pickup pressure.",
            "priority": 2,
            "tags": ["source_protection", "historical_demand", "time_series", "truck_capacity"],
            "active": True,
        },
    ),
    (
        "rule-weekend-recreation-bias",
        "cat-time-series-demand",
        {
            "name": "Weekend Recreation Bias",
            "description": "On weekends, prefer moves that protect leisure-heavy destination zones differently from weekday commuter protection logic.",
            "priority": 3,
            "tags": ["historical_demand", "time_series", "weekend", "rebalancing"],
            "active": True,
        },
    ),
    (
        "rule-limit-single-move-size",
        "cat-truck-ops",
        {
            "name": "Limit Single Move Size",
            "description": "If the planner includes a move-size or loading cap in the request, do not recommend a move that exceeds that stated limit.",
            "priority": 2,
            "tags": ["truck_capacity", "ops", "move_size"],
            "active": True,
        },
    ),
    (
        "rule-preserve-ebike-coverage",
        "cat-equity-ebike",
        {
            "name": "Preserve E-Bike Coverage",
            "description": "Avoid draining e-bike supply from already thin stations unless the target deficit is materially more severe.",
            "priority": 3,
            "tags": ["ebike", "coverage", "equity"],
            "active": True,
        },
    ),
    (
        "rule-monitor-instead-of-churn",
        "cat-truck-ops",
        {
            "name": "Monitor Instead of Churn",
            "description": "When deficits are mild and source/target conditions are close to balanced, recommend monitoring rather than unnecessary truck movement.",
            "priority": 3,
            "tags": ["monitor", "churn", "low_urgency"],
            "active": True,
        },
    ),
    (
        "rule-zone-coverage-floor",
        "cat-equity-ebike",
        {
            "name": "Zone Coverage Floor",
            "description": "Avoid leaving any source zone significantly under-supplied after a move just to solve a single target station.",
            "priority": 2,
            "tags": ["zone_coverage", "equity", "source_protection"],
            "active": True,
        },
    ),
]


def clear_existing_demo_graph():
    print("Clearing existing demo graph so the new mobility DSS has a clean slate...")
    driver = _get_driver()
    with driver:
        session = driver.session()
        with session:
            session.run("MATCH (n) DETACH DELETE n")


def seed_rules():
    print("Creating mobility rule categories...")
    for category in RULE_CATEGORIES:
        payload = dict(category)
        payload["seed_source"] = SEED_SOURCE
        create_rule_category(category["id"], payload)

    print("Creating mobility operational rules...")
    for rule_id, category_id, payload in RULES:
        props = dict(payload)
        props["seed_source"] = SEED_SOURCE
        create_operational_rule(rule_id, props)
        link_rule_to_category(rule_id, category_id)


if __name__ == "__main__":
    clear_existing_demo_graph()
    seed_rules()
    print("Mobility knowledge base loaded.")
