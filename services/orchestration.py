import json
import math
import os
import re
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from threading import Thread
from typing import Any, Dict, List, Optional

import numpy as np
from Config.llm import run_json_prompt, run_prompt
from scipy.optimize import Bounds, LinearConstraint, milp
from services.demand_model import build_demand_context, forecast_station_demand
from services.graph import (
    create_actor,
    create_decision,
    create_evidence,
    link_actor_made_decision,
    link_decision_justified_by_evidence,
    link_decision_follows_rule,
    persist_decision_trace_graph,
    query_graph_candidate_pairs,
    query_rules_by_tags,
    search_similar_decisions,
    sync_live_context_graph,
)
from services.mobility_data import (
    build_dynamic_scenario_starters,
    corridor_traffic_context,
    find_stations_by_prompt,
    get_live_station_snapshot,
    get_traffic_context,
    get_weather_context,
    nearest_station_candidates,
    station_distance_miles,
)

DECISION_VOCAB = ["REBALANCE_NOW", "PROTECT_DOCKS", "MONITOR", "HOLD"]
LLM_FALLBACK_TIMEOUT_SECONDS = 8
MAX_CANDIDATE_MOVES = 24
MAX_CANDIDATE_MOVES_PER_TARGET = 4
MAX_PLAN_STEPS = 4
PLAN_COMPLEXITY_PENALTY = 1.4
DIMINISHING_RETURN_PENALTY = 0.85
MONITOR_OBJECTIVE_THRESHOLD = 5.5
OPTIMIZER_PLAN_SELECTION_MODE = "milp_optimization"
TARGET_POOL_LIMIT = 8
TARGET_POOL_ZONE_CAP = 2
GRAPH_PAIR_TARGET_LIMIT = 8
GRAPH_PAIR_LIMIT = 48
RECOMMENDED_FEED_MAX_MOVES = 10
RECOMMENDED_FEED_MAX_PER_TARGET = 2
RECOMMENDED_FEED_MIN_BIKES = 3
RECOMMENDED_FEED_MIN_SCORE = 8.0
RECOMMENDED_FEED_ANALYST_NAME = "Mr. Know It All"
RECOMMENDED_FEED_ANALYST_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

_RECOMMENDED_FEED_BREAKDOWN_CACHE: Dict[str, Any] = {
    "key": None,
    "value": None,
}


REJECTION_REASON_LABELS = {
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
}


def _fallback_feed_breakdown(
    plan_summary: Dict[str, Any],
    move_plan_steps: List[Dict[str, Any]],
    top_moves: List[Dict[str, Any]],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    optimization_summary: Dict[str, Any],
    demand_context: Dict[str, Any],
) -> str:
    time_context = demand_context.get("time_context") or {}
    horizon = int(time_context.get("forecast_horizon_minutes") or 90)
    weather_text = weather.get("headline", "Unknown weather")
    traffic_text = traffic_context.get("summary", "Traffic layer unavailable")
    plan_type = plan_summary.get("plan_type", "monitor")
    if not move_plan_steps:
        return (
            "**Mr. Know It All's take:**\n\n"
            "Nothing in the live network clears the action threshold right now, so this feed is leaning toward monitoring instead of forcing truck churn. "
            "The optimizer did not find a move portfolio with enough marginal value after distance, traffic, and source-protection costs. "
            "Keep an eye on the most at-risk stations and watch for a sharper demand wave or a cleaner donor-target pairing.\n\n"
            f"- Weather: {weather_text}\n"
            f"- Traffic: {traffic_text}\n"
            f"- Active forecast window: next {horizon} minutes"
        )

    first = move_plan_steps[0]
    stopping = ", ".join(optimization_summary.get("stopping_factors") or ["no strong second step cleared the value threshold"])
    if len(move_plan_steps) == 1:
        return (
            "**Mr. Know It All's take:**\n\n"
            "One move stands out clearly right now, and the rest of the network does not justify piling on extra steps. "
            f"The strongest action is moving {first.get('bikes_to_move', 0)} bikes from {first.get('source_station', 'the donor station')} "
            f"to {first.get('target_station', 'the target station')}. The optimizer stopped at one step because {stopping}.\n\n"
            f"- Weather: {weather_text}\n"
            f"- Traffic: {traffic_text}\n"
            f"- Current plan type: {str(plan_type).replace('_', ' ').title()}"
        )

    move_lines = []
    for step in move_plan_steps[:3]:
        move_lines.append(
            "- Step {step}: {count} bikes from {source} to {target}".format(
                step=step.get("step_number", "?"),
                count=step.get("bikes_to_move", 0),
                source=step.get("source_station", "Unknown source"),
                target=step.get("target_station", "Unknown target"),
            )
        )
    return (
        "**Mr. Know It All's take:**\n\n"
        "The network imbalance is broad enough that a coordinated plan makes more sense than a single isolated move. "
        "The optimizer selected a small portfolio of moves that relieve the highest-value shortages without overusing donor stations.\n\n"
        + "\n".join(move_lines)
        + "\n\n"
        + f"- Weather: {weather_text}\n"
        + f"- Traffic: {traffic_text}\n"
        + f"- Why the plan stopped here: {stopping}"
    )


def _build_feed_breakdown_prompt(
    plan_summary: Dict[str, Any],
    move_plan_steps: List[Dict[str, Any]],
    top_moves: List[Dict[str, Any]],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    optimization_summary: Dict[str, Any],
) -> str:
    time_context = demand_context.get("time_context") or {}
    lines = [
        "You are writing the side-panel operator note for the Recommended Moves tab.",
        "Write as Mr. Know It All, a concise but confident operations analyst.",
        "Explain why the current recommended moves matter right now in plain English.",
        "Do not mention hidden system internals unless they matter operationally.",
        "Use short paragraphs and a few bullets at most.",
        "",
        "Live feed context:",
        f"- Snapshot time: {time_context.get('local_timestamp', 'unknown')}",
        f"- Demand window: {str(time_context.get('peak_label', 'unknown')).replace('_', ' ')}",
        f"- Forecast horizon minutes: {time_context.get('forecast_horizon_minutes', 90)}",
        f"- Weather: {weather.get('headline', 'Unknown')} (disruption={weather.get('disruption_level', 'unknown')})",
        f"- Traffic: {traffic_context.get('summary', 'Traffic layer unavailable')}",
        f"- Plan type: {str(plan_summary.get('plan_type', 'unknown')).replace('_', ' ')}",
        f"- Plan summary: {plan_summary.get('summary', 'No plan summary available')}",
        f"- Optimizer rationale: {optimization_summary.get('reason_plan_size_was_optimal', 'No rationale available')}",
        f"- Stopping factors: {', '.join(optimization_summary.get('stopping_factors') or ['none'])}",
        "",
        "Selected plan steps:",
    ]
    for step in move_plan_steps[:4]:
        lines.append(
            "- Step {step}: {count} bikes from {source} to {target} | {travel} min (+{delay} traffic)".format(
                step=step.get("step_number", "?"),
                count=step.get("bikes_to_move", 0),
                source=step.get("source_station", "Unknown source"),
                target=step.get("target_station", "Unknown target"),
                travel=step.get("travel_time_minutes", 0),
                delay=step.get("traffic_delay_minutes", 0),
            )
        )
    if not move_plan_steps:
        lines.append("- No selected moves. Monitoring is preferred.")
    lines.extend(["", "Other worthwhile live opportunities:"])
    for move in top_moves[:5]:
        lines.append(
            "- Rank {rank}: {count} bikes from {source} to {target} | score {score} | in plan={in_plan}".format(
                rank=move.get("rank", "?"),
                count=move.get("bikes_to_move", 0),
                source=move.get("source_station", "Unknown source"),
                target=move.get("target_station", "Unknown target"),
                score=move.get("benefit_score", 0),
                in_plan="yes" if move.get("in_current_plan") else "no",
            )
        )
    lines.extend(
        [
            "",
            "Write the final answer as a short operator-facing breakdown with the heading 'Mr. Know It All'.",
            "Keep it practical. Explain why this is the right focus right now, and if there is only one move, say why the system did not push into a larger plan.",
        ]
    )
    return "\n".join(lines)


def _run_recommended_feed_breakdown(
    plan_summary: Dict[str, Any],
    move_plan_steps: List[Dict[str, Any]],
    top_moves: List[Dict[str, Any]],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    optimization_summary: Dict[str, Any],
) -> Dict[str, Any]:
    cache_key = json.dumps(
        {
            "plan_summary": plan_summary,
            "move_plan_steps": move_plan_steps,
            "top_moves": top_moves[:5],
            "weather": {
                "headline": weather.get("headline"),
                "disruption_level": weather.get("disruption_level"),
            },
            "traffic": {
                "summary": traffic_context.get("summary"),
                "metro_event_count": traffic_context.get("metro_event_count"),
                "severe_event_count": traffic_context.get("severe_event_count"),
            },
            "time_context": demand_context.get("time_context"),
            "optimization_summary": optimization_summary,
        },
        sort_keys=True,
        default=str,
    )
    cached_value = _RECOMMENDED_FEED_BREAKDOWN_CACHE.get("value")
    if _RECOMMENDED_FEED_BREAKDOWN_CACHE.get("key") == cache_key and cached_value:
        return dict(cached_value)

    fallback_text = _fallback_feed_breakdown(
        plan_summary=plan_summary,
        move_plan_steps=move_plan_steps,
        top_moves=top_moves,
        weather=weather,
        traffic_context=traffic_context,
        optimization_summary=optimization_summary,
        demand_context=demand_context,
    )
    system_prompt = (
        "You are Mr. Know It All, a sharp but readable bike-share operations analyst. "
        "Write a short side-panel briefing for operators. "
        "Stay grounded in the supplied live plan. "
        "Do not invent numbers or stations that are not in the context."
    )
    human_prompt = _build_feed_breakdown_prompt(
        plan_summary=plan_summary,
        move_plan_steps=move_plan_steps,
        top_moves=top_moves,
        weather=weather,
        traffic_context=traffic_context,
        demand_context=demand_context,
        optimization_summary=optimization_summary,
    )
    holder: Dict[str, Any] = {"raw": None, "error": None}

    def _invoke_llm() -> None:
        try:
            holder["raw"] = run_prompt(system_prompt, human_prompt)
        except Exception as exc:  # pragma: no cover - defensive path
            holder["error"] = exc

    worker = Thread(target=_invoke_llm, daemon=True)
    worker.start()
    worker.join(timeout=LLM_FALLBACK_TIMEOUT_SECONDS)
    text = str(holder.get("raw") or "").strip() if not worker.is_alive() else ""
    result = {
        "analyst_name": RECOMMENDED_FEED_ANALYST_NAME,
        "model_label": RECOMMENDED_FEED_ANALYST_MODEL,
        "text": text or fallback_text,
        "fallback_mode": not bool(text),
    }
    _RECOMMENDED_FEED_BREAKDOWN_CACHE["key"] = cache_key
    _RECOMMENDED_FEED_BREAKDOWN_CACHE["value"] = dict(result)
    return result


def _weight_label(value: Any, default: str = "medium") -> str:
    normalized = str(value or default).strip().lower()
    if normalized in {"low", "medium", "high"}:
        return normalized
    return default


def _weight_multiplier(value: Any, low: float = 0.75, medium: float = 1.0, high: float = 1.25) -> float:
    label = _weight_label(value)
    if label == "low":
        return low
    if label == "high":
        return high
    return medium


def _default_intent_profile(request: str, evidence: Optional[List[str]] = None) -> Dict[str, Any]:
    move_limit = _extract_prompt_move_limit(" ".join([request] + (evidence or [])))
    plan_profile = _plan_request_profile(request, evidence)
    text = " ".join([request] + (evidence or [])).lower()
    request_type = "network_assessment"
    if plan_profile.get("max_steps", 1) == 1:
        request_type = "single_rebalance_move"
    elif any(
        token in text
        for token in (
            "coordinated plan",
            "coordinated moves",
            "rank the moves",
            "rank moves",
            "a couple of coordinated moves",
        )
    ):
        request_type = "coordinated_rebalance_plan"
    if "dock" in text or "overflow" in text:
        request_type = "dock_relief"
    return {
        "request_type": request_type,
        "plan_size_preference": int(plan_profile.get("max_steps", 1)),
        "must_rank_moves": plan_profile.get("max_steps", 1) > 1 or "rank" in text,
        "constraints": {
            "max_move_size_bikes": move_limit,
            "avoid_reusing_same_source": any(
                token in text
                for token in (
                    "avoid overusing the same donor",
                    "avoid overusing the same donor station",
                    "avoid reusing the same source",
                    "do not overuse the same donor",
                    "do not overuse the same donor station",
                )
            ),
            "require_practical_distance": any(token in text for token in ("practical", "nearby", "distance", "travel time")),
            "same_zone_preferred": "same zone" in text,
        },
        "priorities": {
            "projected_shortage_weight": "high" if "projected shortage" in text or "forecast" in text else "medium",
            "source_protection_weight": "high" if "source" in text and "shortage" in text else "medium",
            "distance_sensitivity": "high" if any(token in text for token in ("practical", "nearby", "shortest")) else "medium",
            "traffic_sensitivity": "high" if "traffic" in text else "medium",
        },
        "focus": {"zones": [], "stations": [], "time_horizon_preference": "system_default"},
        "explanation_style": "operator_brief",
        "parser_mode": "heuristic_fallback",
        "intent_parse_status": "heuristic_fallback",
    }


def _normalize_intent_profile(parsed: Dict[str, Any], request: str, evidence: Optional[List[str]] = None) -> Dict[str, Any]:
    default = _default_intent_profile(request, evidence)
    constraints = dict(default["constraints"])
    constraints.update(parsed.get("constraints") or {})
    priorities = dict(default["priorities"])
    priorities.update(parsed.get("priorities") or {})
    focus = dict(default["focus"])
    focus.update(parsed.get("focus") or {})

    plan_size = parsed.get("plan_size_preference", default["plan_size_preference"])
    try:
        plan_size = max(1, min(int(plan_size), 5))
    except (TypeError, ValueError):
        plan_size = default["plan_size_preference"]

    max_move_size = constraints.get("max_move_size_bikes")
    try:
        constraints["max_move_size_bikes"] = (
            max(1, int(max_move_size)) if max_move_size is not None else default["constraints"]["max_move_size_bikes"]
        )
    except (TypeError, ValueError):
        constraints["max_move_size_bikes"] = default["constraints"]["max_move_size_bikes"]

    for key in ("avoid_reusing_same_source", "require_practical_distance", "same_zone_preferred"):
        constraints[key] = bool(constraints.get(key))
    for key in ("projected_shortage_weight", "source_protection_weight", "distance_sensitivity", "traffic_sensitivity"):
        priorities[key] = _weight_label(priorities.get(key))

    request_type = str(parsed.get("request_type") or default["request_type"]).strip().lower()
    if request_type not in {
        "coordinated_rebalance_plan",
        "single_rebalance_move",
        "network_assessment",
        "dock_relief",
        "monitoring_check",
    }:
        request_type = default["request_type"]

    focus["zones"] = [str(item).strip() for item in (focus.get("zones") or []) if str(item).strip()][:5]
    focus["stations"] = [str(item).strip() for item in (focus.get("stations") or []) if str(item).strip()][:8]
    focus["time_horizon_preference"] = str(focus.get("time_horizon_preference") or "system_default")

    return {
        "request_type": request_type,
        "plan_size_preference": plan_size,
        "must_rank_moves": bool(parsed.get("must_rank_moves", default["must_rank_moves"])),
        "constraints": constraints,
        "priorities": priorities,
        "focus": focus,
        "explanation_style": str(parsed.get("explanation_style") or default["explanation_style"]),
        "parser_mode": parsed.get("parser_mode") or "llm_intent_parser",
        "intent_parse_status": parsed.get("intent_parse_status") or "llm_success",
    }


def _build_intent_prompt(request: str, evidence: Optional[List[str]] = None) -> str:
    lines = [
        "Parse the following bike-share operations request into structured planning intent.",
        "Do not solve the problem. Only extract the operator's intent, constraints, and priorities.",
        "",
        "Request:",
        request,
    ]
    if evidence:
        lines.extend(["", "Additional context signals:"])
        for item in evidence[:6]:
            lines.append("- {item}".format(item=item))
    lines.extend(
        [
            "",
            "Return strict JSON with exactly these top-level keys:",
            "request_type, plan_size_preference, must_rank_moves, constraints, priorities, focus, explanation_style",
            "",
            "Allowed request_type values:",
            "- coordinated_rebalance_plan",
            "- single_rebalance_move",
            "- network_assessment",
            "- dock_relief",
            "- monitoring_check",
            "",
            "constraints should contain:",
            "- max_move_size_bikes",
            "- avoid_reusing_same_source",
            "- require_practical_distance",
            "- same_zone_preferred",
            "",
            "priorities should contain weight labels low|medium|high for:",
            "- projected_shortage_weight",
            "- source_protection_weight",
            "- distance_sensitivity",
            "- traffic_sensitivity",
            "",
            "focus should contain:",
            "- zones (list of strings)",
            "- stations (list of strings)",
            "- time_horizon_preference",
        ]
    )
    return "\n".join(lines)


def parse_request_intent(request: str, evidence: Optional[List[str]] = None) -> Dict[str, Any]:
    system_prompt = (
        "You are an intent parser for a bike-share operations planning system. "
        "Convert the user's natural-language request into structured planning intent. "
        "Be conservative, do not infer overly specific constraints, and return JSON only."
    )
    human_prompt = _build_intent_prompt(request, evidence)
    try:
        parsed = _extract_json_block(run_json_prompt(system_prompt, human_prompt)) or {}
        if not parsed:
            raise ValueError("Empty intent parse")
        normalized = _normalize_intent_profile(parsed, request, evidence)
        normalized["raw_parser_success"] = bool(parsed)
        normalized["parser_mode"] = "llm_intent_parser"
        normalized["intent_parse_status"] = "llm_success"
        return normalized
    except Exception:
        fallback = _default_intent_profile(request, evidence)
        fallback["raw_parser_success"] = False
        fallback["parser_mode"] = "heuristic_fallback"
        fallback["intent_parse_status"] = "heuristic_fallback"
        return fallback


def _extract_prompt_move_limit(text: str) -> Optional[int]:
    text = str(text or "").lower()
    patterns = [
        r"up to\s+(\d+)\s+bikes?",
        r"no more than\s+(\d+)\s+bikes?",
        r"at most\s+(\d+)\s+bikes?",
        r"max(?:imum)?(?: of)?\s+(\d+)\s+bikes?",
        r"limit(?:ed)? to\s+(\d+)\s+bikes?",
        r"hold(?:s|ing)?\s+up to\s+(\d+)\s+bikes?",
        r"hold(?:s|ing)?\s+(\d+)\s+bikes?",
        r"capacity(?: of)?\s+(\d+)\s+bikes?",
    ]
    matches: List[int] = []
    for pattern in patterns:
        for match in re.findall(pattern, text):
            try:
                matches.append(int(match))
            except ValueError:
                continue
    if not matches:
        return None
    return max(min(matches), 0)


def _plan_request_profile(
    request: str,
    evidence: Optional[List[str]] = None,
    intent_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    if intent_profile:
        plan_size = max(1, min(int(intent_profile.get("plan_size_preference", 1) or 1), 5))
        request_type = str(intent_profile.get("request_type") or "")
        if request_type == "single_rebalance_move":
            return {"min_steps": 1, "max_steps": 1}
        if request_type == "coordinated_rebalance_plan":
            return {"min_steps": 0, "max_steps": min(max(plan_size, 3), MAX_PLAN_STEPS)}
        if request_type == "network_assessment":
            return {"min_steps": 0, "max_steps": min(max(plan_size, 3), MAX_PLAN_STEPS)}
        if request_type == "monitoring_check":
            return {"min_steps": 0, "max_steps": min(plan_size, MAX_PLAN_STEPS)}
        return {"min_steps": 0, "max_steps": min(plan_size, MAX_PLAN_STEPS)}

    text = " ".join([request] + (evidence or [])).lower()
    explicit_multi = any(
        token in text
        for token in (
            "coordinated plan",
            "rank the moves",
            "rank moves",
            "top rebalance moves",
            "moves operations should consider",
            "moves operations should execute",
            "set of moves",
            "next moves",
            "multiple moves",
            "more than one move",
            "more than one rebalance move",
            "coordinated rebalance plan",
            "instead of forcing everything into a single recommendation",
            "a couple of coordinated moves",
            "one move or a few",
            "look over the network",
            "look over the system",
            "where should we focus",
            "what should operations do next",
            "where should i be focusing",
        )
    )
    explicit_single = any(
        token in text
        for token in (
            "single best",
            "one move",
            "only one move",
            "one truck move",
            "single move",
        )
    )
    requested_steps = None
    match = re.search(r"(top|best)?\s*(\d+)\s+(?:rebalance\s+)?moves?", text)
    if match:
        try:
            requested_steps = max(1, min(int(match.group(2)), 5))
        except ValueError:
            requested_steps = None
    if explicit_multi and "one move" in text:
        explicit_single = False

    if explicit_single and requested_steps is None:
        return {"min_steps": 1, "max_steps": 1}
    if requested_steps:
        return {"min_steps": 0, "max_steps": requested_steps}
    if explicit_multi:
        return {"min_steps": 0, "max_steps": 3}
    return {"min_steps": 0, "max_steps": 3}


def extract_tags_from_request(
    request: str,
    evidence: Optional[List[str]] = None,
    intent_profile: Optional[Dict[str, Any]] = None,
) -> List[str]:
    text = " ".join([request] + (evidence or [])).lower()
    keywords = {
        "rain": ["weather", "rain", "urgency"],
        "storm": ["weather", "urgency"],
        "snow": ["weather", "urgency"],
        "dock": ["dock_pressure", "overflow"],
        "overflow": ["dock_pressure", "overflow"],
        "empty": ["stockout", "availability"],
        "stockout": ["stockout", "availability"],
        "commute": ["commuter", "availability"],
        "rush": ["commuter", "urgency"],
        "surplus": ["surplus", "rebalancing"],
        "ebike": ["ebike", "equity"],
        "e-bike": ["ebike", "equity"],
        "truck": ["truck_radius", "ops"],
        "van": ["truck_radius", "ops"],
        "event": ["surge", "urgency"],
        "rebalance": ["rebalancing", "availability"],
    }
    tags = set(["rebalancing"])
    for keyword, mapped_tags in keywords.items():
        if keyword in text:
            tags.update(mapped_tags)
    if _extract_prompt_move_limit(text) is not None:
        tags.add("truck_capacity")
    if intent_profile:
        request_type = str(intent_profile.get("request_type") or "")
        constraints = intent_profile.get("constraints") or {}
        priorities = intent_profile.get("priorities") or {}
        if request_type in {"coordinated_rebalance_plan", "single_rebalance_move"}:
            tags.update(["rebalancing", "availability"])
        if request_type == "dock_relief":
            tags.update(["dock_pressure", "overflow"])
        if constraints.get("max_move_size_bikes") is not None:
            tags.add("truck_capacity")
        if constraints.get("require_practical_distance") or constraints.get("same_zone_preferred"):
            tags.add("truck_radius")
        if priorities.get("projected_shortage_weight") == "high":
            tags.update(["historical_demand", "time_series"])
        if priorities.get("source_protection_weight") == "high":
            tags.add("source_protection")
    return sorted(tags)


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _normalize_confidence(value: Any) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.82
    return max(0.0, min(conf, 1.0))


def _forecast_window_label(demand_context: Dict[str, Any]) -> str:
    window = int((demand_context.get("time_context") or {}).get("forecast_horizon_minutes") or 90)
    return "{window}-minute".format(window=window)


def _intent_constraints_summary(intent_profile: Optional[Dict[str, Any]]) -> str:
    if not intent_profile:
        return "No structured constraints"
    constraints = intent_profile.get("constraints") or {}
    parts: List[str] = []
    if constraints.get("max_move_size_bikes") is not None:
        parts.append("max move {count} bikes".format(count=constraints.get("max_move_size_bikes")))
    if constraints.get("avoid_reusing_same_source"):
        parts.append("avoid reusing same source")
    if constraints.get("require_practical_distance"):
        parts.append("favor practical distance")
    if constraints.get("same_zone_preferred"):
        parts.append("prefer same-zone moves")
    return ", ".join(parts) if parts else "No explicit hard constraints"


def _intent_priorities_summary(intent_profile: Optional[Dict[str, Any]]) -> str:
    if not intent_profile:
        return "Default priorities"
    priorities = intent_profile.get("priorities") or {}
    return (
        "projected shortage={shortage}, source protection={source}, distance={distance}, traffic={traffic}"
    ).format(
        shortage=_weight_label(priorities.get("projected_shortage_weight")),
        source=_weight_label(priorities.get("source_protection_weight")),
        distance=_weight_label(priorities.get("distance_sensitivity")),
        traffic=_weight_label(priorities.get("traffic_sensitivity")),
    )


def _intent_focus_summary(intent_profile: Optional[Dict[str, Any]]) -> str:
    if not intent_profile:
        return "System-wide network scan"
    focus = intent_profile.get("focus") or {}
    zones = [str(item).strip() for item in (focus.get("zones") or []) if str(item).strip()]
    stations = [str(item).strip() for item in (focus.get("stations") or []) if str(item).strip()]
    parts: List[str] = []
    if zones:
        parts.append("zones: " + ", ".join(zones[:3]))
    if stations:
        parts.append("stations: " + ", ".join(stations[:4]))
    if focus.get("time_horizon_preference") and str(focus.get("time_horizon_preference")) != "system_default":
        parts.append("time horizon: " + str(focus.get("time_horizon_preference")))
    return " | ".join(parts) if parts else "System-wide network scan"


def _rule_activation_reason(
    rule: Dict[str, Any],
    move: Dict[str, Any],
    weather: Dict[str, Any],
    demand_context: Dict[str, Any],
) -> Optional[str]:
    name = str(rule.get("name") or "")
    lowered = name.lower()
    window = int((demand_context.get("time_context") or {}).get("forecast_horizon_minutes") or 90)
    target_station = move.get("target_station") or "the target station"
    source_station = move.get("source_station") or "the source station"
    if lowered == "protect empty commuter stations":
        if max(
            int(move.get("target_station_data", {}).get("bike_deficit", 0) or 0),
            int(move.get("target_projected_bike_shortage", 0) or 0),
        ) > 0:
            return "{target} is already short on bikes or remains at risk over the next {window} minutes.".format(
                target=target_station,
                window=window,
            )
    if lowered == "protect forecasted drain zones":
        if (
            move.get("target_historical_direction") == "draining"
            and int(move.get("target_expected_pickups_90m", 0) or 0)
            > int(move.get("target_expected_returns_90m", 0) or 0)
        ):
            return "{zone} is forecast to drain over the next {window} minutes, so projected shortage matters in the score.".format(
                zone=move.get("target_zone") or "the target zone",
                window=window,
            )
    if lowered == "nearby surplus first":
        max_distance = float(rule.get("max_preferred_distance_miles") or 3.5)
        distance = float(move.get("travel_distance_miles") or 0.0)
        if distance <= max_distance:
            return "{source} stays within the nearby-surplus radius at {distance:.2f} miles.".format(
                source=source_station,
                distance=distance,
            )
    if lowered == "rain surge pre-positioning":
        weather_text = "{headline} {level}".format(
            headline=weather.get("headline", ""),
            level=weather.get("disruption_level", ""),
        ).lower()
        if weather.get("disruption_level") in {"medium", "high"} or any(
            token in weather_text for token in ("rain", "storm", "snow")
        ):
            return "Weather conditions add uncertainty, so the move is biased toward protecting service before demand shifts."
    if lowered == "weekend recreation bias":
        if bool((demand_context.get("time_context") or {}).get("is_weekend")):
            return "The system is in a weekend operating window, so leisure demand patterns are weighted differently."
    if lowered == "avoid dock overflow":
        if move.get("recommended_action") == "PROTECT_DOCKS" or int(
            move.get("source_station_data", {}).get("dock_deficit", 0) or 0
        ) > 0:
            return "{source} is under dock pressure, so freeing return capacity is part of the recommendation.".format(
                source=source_station
            )
    if lowered == "limit single move size":
        limit = move.get("move_size_limit_bikes")
        if limit is not None and int(move.get("bikes_to_move", 0) or 0) > 0:
            return "The operator supplied a move-size limit of {limit} bikes, and the recommendation stays within that cap.".format(
                limit=limit
            )
    return None


def _active_rules_for_move(
    rules: List[Dict[str, Any]],
    move: Dict[str, Any],
    weather: Dict[str, Any],
    demand_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    active_rules: List[Dict[str, Any]] = []
    seen_names = set()
    for rule in rules:
        name = str(rule.get("name") or "")
        if not name or name in seen_names:
            continue
        reason = _rule_activation_reason(rule, move, weather, demand_context)
        if not reason:
            continue
        annotated = dict(rule)
        annotated["activation_reason"] = reason
        active_rules.append(annotated)
        seen_names.add(name)
    if not active_rules and rules:
        fallback_rule = dict(rules[0])
        fallback_rule["activation_reason"] = "This rule matched the request context and remained relevant after scoring the candidate moves."
        active_rules.append(fallback_rule)
    return active_rules


def _active_rules_for_plan(
    rules: List[Dict[str, Any]],
    move_plan: List[Dict[str, Any]],
    weather: Dict[str, Any],
    demand_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not move_plan:
        return []
    if len(move_plan) == 1:
        return _active_rules_for_move(rules, move_plan[0], weather, demand_context)

    active_rules: List[Dict[str, Any]] = []
    seen_names = set()
    for step_idx, move in enumerate(move_plan, start=1):
        for rule in rules:
            name = str(rule.get("name") or "")
            if not name or name in seen_names:
                continue
            reason = _rule_activation_reason(rule, move, weather, demand_context)
            if not reason:
                continue
            annotated = dict(rule)
            annotated["activation_reason"] = "Plan step {idx}: {reason}".format(
                idx=step_idx,
                reason=reason,
            )
            active_rules.append(annotated)
            seen_names.add(name)
    if not active_rules and rules:
        fallback_rule = dict(rules[0])
        fallback_rule["activation_reason"] = "This rule remained relevant after the coordinated plan was assembled."
        active_rules.append(fallback_rule)
    return active_rules


def _heuristic_action(target: Dict[str, Any], weather: Dict[str, Any], tags: List[str], bikes_to_move: int) -> str:
    if target.get("dock_deficit", 0) >= target.get("bike_deficit", 0) and "dock_pressure" in tags:
        return "PROTECT_DOCKS"
    if bikes_to_move <= 0:
        return "MONITOR"
    if weather.get("disruption_level") == "high" and bikes_to_move < 5:
        return "HOLD"
    return "REBALANCE_NOW"


def _distance_move_cap(distance: float, same_zone: bool, dock_relief_mode: bool) -> int:
    if dock_relief_mode:
        if distance <= 0.75:
            cap = 12
        elif distance <= 1.5:
            cap = 10
        elif distance <= 3.0:
            cap = 8
        else:
            cap = 6
    else:
        if distance <= 0.75:
            cap = 18
        elif distance <= 1.5:
            cap = 16
        elif distance <= 2.5:
            cap = 14
        elif distance <= 4.0:
            cap = 12
        else:
            cap = 10
        if not same_zone:
            cap = max(cap - 2, 8)
    return cap


def _recommended_supply_move_size(
    source: Dict[str, Any],
    target: Dict[str, Any],
    distance: float,
    weather: Dict[str, Any],
    tags: List[str],
    source_forecast: Optional[Dict[str, Any]] = None,
    target_forecast: Optional[Dict[str, Any]] = None,
) -> int:
    same_zone = source.get("zone") == target.get("zone")
    target_service_ratio = 0.35
    if "commuter" in tags or "availability" in tags:
        target_service_ratio += 0.08
    if "urgency" in tags:
        target_service_ratio += 0.04
    if weather.get("disruption_level") == "medium":
        target_service_ratio += 0.03
    elif weather.get("disruption_level") == "high":
        target_service_ratio += 0.06

    target_goal = int(round(target.get("capacity", 0) * min(target_service_ratio, 0.55)))
    target_shortfall = max(target_goal - target.get("num_bikes_available", 0), 0)
    if target_forecast:
        projected_shortfall = int(target_forecast.get("projected_bike_shortage", 0) or 0)
        projected_pickups = int(target_forecast.get("expected_pickups_90m", 0) or 0)
        target_shortfall = max(
            target_shortfall,
            projected_shortfall,
            int(round(projected_pickups * 0.55)),
        )
    target_shortfall = max(target_shortfall, max(target.get("bike_deficit", 0), 2))

    source_reserve_ratio = 0.45
    if same_zone and distance <= 1.0:
        source_reserve_ratio = 0.40
    if weather.get("disruption_level") == "high":
        source_reserve_ratio += 0.05

    available_supply = max(
        source.get("num_bikes_available", 0) - int(round(source.get("capacity", 0) * source_reserve_ratio)),
        0,
    )
    available_supply = max(available_supply, source.get("bike_surplus", 0))
    if source_forecast:
        future_source_risk = int(source_forecast.get("projected_bike_shortage", 0) or 0)
        source_drain = max(
            int(source_forecast.get("expected_pickups_90m", 0) or 0)
            - int(source_forecast.get("expected_returns_90m", 0) or 0),
            0,
        )
        available_supply = max(available_supply - max(future_source_risk, int(round(source_drain * 0.35))), 0)

    move_cap = _distance_move_cap(distance, same_zone=same_zone, dock_relief_mode=False)
    if ("commuter" in tags or "urgency" in tags) and distance <= 1.5:
        move_cap += 2

    bikes_to_move = min(available_supply, target_shortfall, move_cap)
    return bikes_to_move if bikes_to_move >= 2 else 0


def _recommended_dock_relief_move_size(
    source: Dict[str, Any],
    target: Dict[str, Any],
    distance: float,
    weather: Dict[str, Any],
    tags: List[str],
    source_forecast: Optional[Dict[str, Any]] = None,
    target_forecast: Optional[Dict[str, Any]] = None,
) -> int:
    available_removal = max(
        source.get("num_bikes_available", 0) - int(round(source.get("capacity", 0) * 0.35)),
        0,
    )
    dock_acceptance = max(
        target.get("num_docks_available", 0) - int(round(target.get("capacity", 0) * 0.20)),
        0,
    )
    if available_removal <= 0 or dock_acceptance <= 0:
        return 0

    if source_forecast:
        projected_dock_shortage = int(source_forecast.get("projected_dock_shortage", 0) or 0)
        projected_returns = int(source_forecast.get("expected_returns_90m", 0) or 0)
        available_removal = min(
            source.get("num_bikes_available", 0),
            max(
                available_removal,
                projected_dock_shortage,
                int(round(projected_returns * 0.45)),
            ),
        )
    if target_forecast:
        target_fill_risk = int(target_forecast.get("projected_dock_shortage", 0) or 0)
        future_pickups = int(target_forecast.get("expected_pickups_90m", 0) or 0)
        dock_acceptance = max(dock_acceptance - max(target_fill_risk, int(round(future_pickups * 0.25))), 0)
        if dock_acceptance <= 0:
            return 0

    desired_release = max(
        source.get("dock_deficit", 0),
        int(round(source.get("capacity", 0) * 0.10)),
        2,
    )
    if source_forecast:
        desired_release = max(desired_release, int(source_forecast.get("projected_dock_shortage", 0) or 0))
    if "overflow" in tags or "urgency" in tags:
        desired_release += 2
    if weather.get("disruption_level") == "high":
        desired_release += 1

    move_cap = _distance_move_cap(
        distance,
        same_zone=source.get("zone") == target.get("zone"),
        dock_relief_mode=True,
    )
    bikes_to_move = min(available_removal, dock_acceptance, desired_release, move_cap)
    return bikes_to_move if bikes_to_move >= 2 else 0


def _target_pool(snapshot: Dict[str, Any], request: str, tags: List[str]) -> List[Dict[str, Any]]:
    def _diversify_targets(stations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        diversified: List[Dict[str, Any]] = []
        zone_counts: Dict[str, int] = {}
        seen_station_ids = set()
        for station in stations:
            station_id = station.get("station_id")
            if not station_id or station_id in seen_station_ids:
                continue
            zone = station.get("zone") or "Unknown zone"
            if zone_counts.get(zone, 0) >= TARGET_POOL_ZONE_CAP:
                continue
            diversified.append(station)
            seen_station_ids.add(station_id)
            zone_counts[zone] = zone_counts.get(zone, 0) + 1
            if len(diversified) >= TARGET_POOL_LIMIT:
                break
        return diversified

    stations = snapshot.get("stations", [])
    mentioned = find_stations_by_prompt(request, stations)
    if mentioned:
        if "stockout" in tags or "availability" in tags:
            return sorted(
                mentioned,
                key=lambda item: (
                    item.get("bike_deficit", 0),
                    item.get("dock_deficit", 0),
                    item.get("capacity", 0),
                ),
                reverse=True,
            )[:TARGET_POOL_LIMIT]
        if "dock_pressure" in tags:
            return sorted(
                mentioned,
                key=lambda item: (
                    item.get("dock_deficit", 0),
                    item.get("bike_deficit", 0),
                    item.get("capacity", 0),
                ),
                reverse=True,
            )[:TARGET_POOL_LIMIT]
        return sorted(
            mentioned,
            key=lambda item: (
                item.get("bike_deficit", 0),
                item.get("dock_deficit", 0),
                item.get("capacity", 0),
            ),
            reverse=True,
        )[:TARGET_POOL_LIMIT]
    if "dock_pressure" in tags:
        return _diversify_targets(snapshot.get("top_dock_pressure_stations", []))
    return _diversify_targets(snapshot.get("top_shortage_stations", []))


def _build_candidate_move(
    source: Dict[str, Any],
    move_target: Dict[str, Any],
    distance: float,
    weather: Dict[str, Any],
    tags: List[str],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    source_forecast: Dict[str, Any],
    target_forecast: Dict[str, Any],
    dock_relief_mode: bool,
    move_size_limit_bikes: Optional[int],
    intent_profile: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    intent_profile = intent_profile or {}
    constraints = intent_profile.get("constraints") or {}
    priorities = intent_profile.get("priorities") or {}
    focus = intent_profile.get("focus") or {}

    if dock_relief_mode:
        bikes_to_move = _recommended_dock_relief_move_size(
            source=source,
            target=move_target,
            distance=distance,
            weather=weather,
            tags=tags,
            source_forecast=source_forecast,
            target_forecast=target_forecast,
        )
    else:
        bikes_to_move = _recommended_supply_move_size(
            source=source,
            target=move_target,
            distance=distance,
            weather=weather,
            tags=tags,
            source_forecast=source_forecast,
            target_forecast=target_forecast,
        )
    if bikes_to_move <= 0:
        return None
    if move_size_limit_bikes is not None:
        bikes_to_move = min(bikes_to_move, int(move_size_limit_bikes))
    if bikes_to_move <= 0:
        return None

    same_zone = source.get("zone") == move_target.get("zone")
    shortage_multiplier = _weight_multiplier(
        priorities.get("projected_shortage_weight"),
        low=0.82,
        medium=1.0,
        high=1.28,
    )
    source_protection_multiplier = _weight_multiplier(
        priorities.get("source_protection_weight"),
        low=0.78,
        medium=1.0,
        high=1.32,
    )
    distance_multiplier = _weight_multiplier(
        priorities.get("distance_sensitivity"),
        low=0.72,
        medium=1.0,
        high=1.35,
    )
    traffic_multiplier = _weight_multiplier(
        priorities.get("traffic_sensitivity"),
        low=0.65,
        medium=1.0,
        high=1.4,
    )

    zone_bonus = 1.0 if same_zone else 0.0
    same_zone_preference_adjustment = 0.0
    if constraints.get("same_zone_preferred"):
        same_zone_preference_adjustment = 1.4 if same_zone else -1.2

    practical_distance_penalty = 0.0
    if constraints.get("require_practical_distance"):
        practical_distance_penalty = max(distance - 1.5, 0.0) * 0.95

    focus_zone_names = {
        str(item).strip().casefold() for item in (focus.get("zones") or []) if str(item).strip()
    }
    focus_station_names = {
        str(item).strip().casefold() for item in (focus.get("stations") or []) if str(item).strip()
    }
    focus_bonus = 0.0
    if move_target.get("zone", "").casefold() in focus_zone_names:
        focus_bonus += 1.8
    if source.get("zone", "").casefold() in focus_zone_names:
        focus_bonus += 0.8
    if move_target.get("name", "").casefold() in focus_station_names:
        focus_bonus += 2.4
    if source.get("name", "").casefold() in focus_station_names:
        focus_bonus += 1.2

    weather_bonus = 2.5 if weather.get("disruption_level") == "medium" else 0.0
    if weather.get("disruption_level") == "high":
        weather_bonus = 4.0

    future_target_bike_risk = max(
        move_target.get("bike_deficit", 0),
        int(target_forecast.get("projected_bike_shortage", 0) or 0),
    )
    future_target_dock_risk = max(
        move_target.get("dock_deficit", 0),
        int(target_forecast.get("projected_dock_shortage", 0) or 0),
    )
    future_source_bike_risk = max(
        source.get("bike_deficit", 0),
        int(source_forecast.get("projected_bike_shortage", 0) or 0),
    )
    future_source_dock_risk = max(
        source.get("dock_deficit", 0),
        int(source_forecast.get("projected_dock_shortage", 0) or 0),
    )
    target_drain_bonus = max(
        int(target_forecast.get("expected_pickups_90m", 0) or 0)
        - int(target_forecast.get("expected_returns_90m", 0) or 0),
        0,
    )
    target_fill_bonus = max(
        int(target_forecast.get("expected_returns_90m", 0) or 0)
        - int(target_forecast.get("expected_pickups_90m", 0) or 0),
        0,
    )
    historical_alignment_bonus = 0.0
    if not dock_relief_mode and target_forecast.get("historical_direction") == "draining":
        historical_alignment_bonus += 1.4
    if dock_relief_mode and source_forecast.get("historical_direction") == "filling":
        historical_alignment_bonus += 1.2

    traffic_effect = corridor_traffic_context(source, move_target, traffic_context)
    base_travel_time_minutes = int(max(12, round(distance * 8.5 + 5)))
    travel_time_minutes = base_travel_time_minutes + int(traffic_effect.get("traffic_delay_minutes", 0))
    target_shortage_component = future_target_bike_risk * 2.8 * shortage_multiplier
    target_dock_component = future_target_dock_risk * 2.0
    move_size_component = bikes_to_move * 1.5
    forecast_drain_component = target_drain_bonus * 0.22 * shortage_multiplier
    distance_penalty_component = (distance * 1.15 * distance_multiplier) + practical_distance_penalty
    traffic_penalty_component = traffic_effect.get("traffic_penalty_score", 0.0) * 1.4 * traffic_multiplier
    delay_penalty_component = traffic_effect.get("traffic_delay_minutes", 0) * 0.18 * traffic_multiplier
    source_protection_component = future_source_bike_risk * 1.45 * source_protection_multiplier
    source_dock_component = future_source_dock_risk * 0.55
    target_fill_penalty_component = max(move_target.get("bike_fill_ratio", 0) - 0.2, 0) * 4.0
    score_breakdown = {
        "Target shortage pressure": round(target_shortage_component, 2),
        "Target dock pressure": round(target_dock_component, 2),
        "Move size benefit": round(move_size_component, 2),
        "Forecast drain bonus": round(forecast_drain_component, 2),
        "Weather bonus": round(weather_bonus, 2),
        "Same-zone bonus": round(zone_bonus, 2),
        "Intent same-zone preference": round(same_zone_preference_adjustment, 2),
        "Intent focus bonus": round(focus_bonus, 2),
        "Historical alignment": round(historical_alignment_bonus, 2),
        "Distance penalty": round(-distance_penalty_component, 2),
        "Traffic penalty": round(-traffic_penalty_component, 2),
        "Delay penalty": round(-delay_penalty_component, 2),
        "Source protection": round(-source_protection_component, 2),
        "Target fill penalty": round(-target_fill_penalty_component, 2),
    }
    benefit_score = round(
        target_shortage_component
        + target_dock_component
        + move_size_component
        + forecast_drain_component
        + weather_bonus
        + zone_bonus
        + same_zone_preference_adjustment
        + focus_bonus
        + historical_alignment_bonus
        - distance_penalty_component
        - traffic_penalty_component
        - delay_penalty_component
        - source_protection_component
        - source_dock_component
        - target_fill_penalty_component,
        2,
    )
    if dock_relief_mode:
        dock_adjustments = {
            "Dock relief bonus": round(future_source_dock_risk * 2.9, 2),
            "Target fill bonus": round(target_fill_bonus * 0.24, 2),
            "Dock absorption bonus": round(move_target.get("num_docks_available", 0) * 0.2, 2),
            "Target shortage penalty": round(-(future_target_bike_risk * 0.9), 2),
            "Target dock penalty": round(-(future_target_dock_risk * 0.65), 2),
        }
        benefit_score = round(
            benefit_score
            + (future_source_dock_risk * 2.9)
            + (target_fill_bonus * 0.24)
            + (move_target.get("num_docks_available", 0) * 0.2)
            - (future_target_bike_risk * 0.9)
            - (future_target_dock_risk * 0.65),
            2,
        )
        score_breakdown.update(dock_adjustments)

    return {
        "recommended_action": _heuristic_action(move_target, weather, tags, bikes_to_move),
        "source_station": source["name"],
        "source_station_id": source["station_id"],
        "source_zone": source["zone"],
        "source_bikes_available": source["num_bikes_available"],
        "source_station_data": source,
        "target_station": move_target["name"],
        "target_station_id": move_target["station_id"],
        "target_zone": move_target["zone"],
        "target_bikes_available": move_target["num_bikes_available"],
        "target_docks_available": move_target["num_docks_available"],
        "target_station_data": move_target,
        "bikes_to_move": bikes_to_move,
        "move_size_limit_bikes": move_size_limit_bikes,
        "travel_distance_miles": round(distance, 2),
        "base_travel_time_minutes": base_travel_time_minutes,
        "travel_time_minutes": travel_time_minutes,
        "benefit_score": benefit_score,
        "weather_headline": weather.get("headline"),
        "move_objective": "dock_relief" if dock_relief_mode else "bike_supply",
        "traffic_delay_minutes": traffic_effect.get("traffic_delay_minutes", 0),
        "traffic_penalty_score": traffic_effect.get("traffic_penalty_score", 0.0),
        "traffic_event_count": traffic_effect.get("traffic_event_count", 0),
        "traffic_summary": traffic_effect.get("traffic_summary"),
        "traffic_events": traffic_effect.get("traffic_events", []),
        "source_forecast_summary": source_forecast.get("forecast_summary"),
        "target_forecast_summary": target_forecast.get("forecast_summary"),
        "source_historical_direction": source_forecast.get("historical_direction"),
        "target_historical_direction": target_forecast.get("historical_direction"),
        "source_expected_pickups_90m": source_forecast.get("expected_pickups_90m", 0),
        "source_expected_returns_90m": source_forecast.get("expected_returns_90m", 0),
        "target_expected_pickups_90m": target_forecast.get("expected_pickups_90m", 0),
        "target_expected_returns_90m": target_forecast.get("expected_returns_90m", 0),
        "source_projected_bikes_90m": source_forecast.get("projected_bikes_90m", 0),
        "source_projected_docks_90m": source_forecast.get("projected_docks_90m", 0),
        "target_projected_bikes_90m": target_forecast.get("projected_bikes_90m", 0),
        "target_projected_docks_90m": target_forecast.get("projected_docks_90m", 0),
        "source_projected_bike_shortage": source_forecast.get("projected_bike_shortage", 0),
        "source_projected_dock_shortage": source_forecast.get("projected_dock_shortage", 0),
        "target_projected_bike_shortage": target_forecast.get("projected_bike_shortage", 0),
        "target_projected_dock_shortage": target_forecast.get("projected_dock_shortage", 0),
        "score_breakdown": score_breakdown,
        "intent_focus_bonus": round(focus_bonus, 2),
    }


def _candidate_moves(
    request: str,
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
    tags: List[str],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    station_forecasts: Dict[str, Dict[str, Any]],
    move_size_limit_bikes: Optional[int],
    intent_profile: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    candidate_moves: List[Dict[str, Any]] = []
    all_stations = snapshot.get("stations", [])
    station_by_id = {
        station["station_id"]: station for station in all_stations if station.get("station_id")
    }
    focus = (intent_profile or {}).get("focus") or {}
    focus_station_names = {
        str(item).strip().casefold() for item in (focus.get("stations") or []) if str(item).strip()
    }
    focus_station_matches = [
        station
        for station in all_stations
        if station.get("name", "").casefold() in focus_station_names
    ]
    mentioned_stations = find_stations_by_prompt(request, all_stations)
    for station in focus_station_matches:
        if not any(existing.get("station_id") == station.get("station_id") for existing in mentioned_stations):
            mentioned_stations.append(station)
    mentioned_ids = {station["station_id"] for station in mentioned_stations}
    candidate_targets = _target_pool(snapshot, request, tags)
    candidate_target_ids = [
        station.get("station_id") for station in candidate_targets if station.get("station_id")
    ]
    graph_pairs = query_graph_candidate_pairs(
        sorted(mentioned_ids),
        tags,
        target_limit=max(GRAPH_PAIR_TARGET_LIMIT, len(candidate_target_ids)),
        pair_limit=GRAPH_PAIR_LIMIT,
        target_station_ids=candidate_target_ids,
    )
    if graph_pairs:
        for pair in graph_pairs:
            graph_source = pair.get("source", {})
            graph_target = pair.get("target", {})
            candidate_neighbor = dict(station_by_id.get(graph_source.get("station_id"), graph_source))
            target = dict(station_by_id.get(graph_target.get("station_id"), graph_target))
            distance = float(pair.get("distance_miles", 0.0))
            dock_relief_mode = (
                "dock_pressure" in tags
                and target.get("dock_deficit", 0) > target.get("bike_deficit", 0)
            )
            if dock_relief_mode:
                source = target
                move_target = candidate_neighbor
                source_forecast = dict(station_forecasts.get(source.get("station_id"), pair.get("target_forecast", {})))
                target_forecast = dict(station_forecasts.get(move_target.get("station_id"), pair.get("source_forecast", {})))
            else:
                source = candidate_neighbor
                move_target = target
                source_forecast = dict(station_forecasts.get(source.get("station_id"), pair.get("source_forecast", {})))
                target_forecast = dict(station_forecasts.get(move_target.get("station_id"), pair.get("target_forecast", {})))
            move = _build_candidate_move(
                source=source,
                move_target=move_target,
                distance=distance,
                weather=weather,
                tags=tags,
                traffic_context=traffic_context,
                demand_context=demand_context,
                source_forecast=source_forecast,
                target_forecast=target_forecast,
                dock_relief_mode=dock_relief_mode,
                move_size_limit_bikes=move_size_limit_bikes,
                intent_profile=intent_profile,
            )
            if move:
                candidate_moves.append(move)

    for target in candidate_targets:
        dock_relief_mode = (
            "dock_pressure" in tags
            and target.get("dock_deficit", 0) > target.get("bike_deficit", 0)
        )
        if len(mentioned_ids) > 1:
            nearby = [
                (station, station_distance_miles(target, station))
                for station in mentioned_stations
                if station.get("station_id") != target.get("station_id")
            ]
            nearby.sort(key=lambda item: item[1])
        else:
            nearby = nearest_station_candidates(target, all_stations, limit=30)

        for neighbor, distance in nearby:
            if dock_relief_mode:
                source = target
                move_target = neighbor
            else:
                source = neighbor
                move_target = target

            source_forecast = dict(station_forecasts.get(source.get("station_id"), forecast_station_demand(source, demand_context)))
            target_forecast = dict(station_forecasts.get(move_target.get("station_id"), forecast_station_demand(move_target, demand_context)))
            move = _build_candidate_move(
                source=source,
                move_target=move_target,
                distance=distance,
                weather=weather,
                tags=tags,
                traffic_context=traffic_context,
                demand_context=demand_context,
                source_forecast=source_forecast,
                target_forecast=target_forecast,
                dock_relief_mode=dock_relief_mode,
                move_size_limit_bikes=move_size_limit_bikes,
                intent_profile=intent_profile,
            )
            if move:
                candidate_moves.append(move)
    candidate_moves.sort(
        key=lambda item: (item.get("intent_focus_bonus", 0), item["benefit_score"]),
        reverse=True,
    )
    deduped: List[Dict[str, Any]] = []
    seen = set()
    target_counts: Dict[str, int] = {}
    for move in candidate_moves:
        key = (move["source_station_id"], move["target_station_id"])
        if key in seen:
            continue
        target_id = move.get("target_station_id")
        if target_id:
            count_for_target = target_counts.get(target_id, 0)
            if count_for_target >= MAX_CANDIDATE_MOVES_PER_TARGET:
                continue
            target_counts[target_id] = count_for_target + 1
        seen.add(key)
        deduped.append(move)
    return deduped[:MAX_CANDIDATE_MOVES]


def _initial_residual_station_state(candidate_moves: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    residual: Dict[str, Dict[str, Any]] = {}
    for move in candidate_moves:
        for key in ("source_station_data", "target_station_data"):
            station = move.get(key) or {}
            station_id = station.get("station_id")
            if not station_id or station_id in residual:
                continue
            residual[station_id] = {
                "station_id": station_id,
                "name": station.get("name"),
                "zone": station.get("zone"),
                "capacity": int(station.get("capacity") or 0),
                "bikes": int(station.get("num_bikes_available") or 0),
                "docks": int(station.get("num_docks_available") or 0),
                "source_uses": 0,
                "target_uses": 0,
            }
    return residual


def _minimum_useful_move_size(move: Dict[str, Any]) -> int:
    desired_bikes = max(int(move.get("bikes_to_move") or 0), 0)
    if desired_bikes <= 0:
        return 0
    if desired_bikes >= 3:
        return min(desired_bikes, 3)
    return min(desired_bikes, 2)


def _optimizer_slot_cost(step_number: int) -> float:
    return round(
        PLAN_COMPLEXITY_PENALTY + max(step_number - 1, 0) * DIMINISHING_RETURN_PENALTY,
        4,
    )


def _move_source_limit(move: Dict[str, Any]) -> int:
    source = move.get("source_station_data") or {}
    action = move.get("recommended_action")
    capacity = int(source.get("capacity") or 0)
    live_bikes = int(source.get("num_bikes_available") or 0)
    if action == "PROTECT_DOCKS":
        reserve = int(round(capacity * 0.25))
        return max(live_bikes - reserve, 0)

    reserve = max(
        int(round(capacity * 0.35)),
        int(move.get("source_projected_bike_shortage") or 0),
    )
    available = max(live_bikes - reserve, 0)
    return max(available, int(source.get("bike_surplus") or 0))


def _move_target_limit(move: Dict[str, Any]) -> int:
    target = move.get("target_station_data") or {}
    action = move.get("recommended_action")
    capacity = int(target.get("capacity") or 0)
    live_docks = int(target.get("num_docks_available") or 0)
    target_acceptance = max(live_docks - int(round(capacity * 0.10)), 0)
    if action == "PROTECT_DOCKS":
        return target_acceptance

    target_need = max(
        int(target.get("bike_deficit") or 0),
        int(move.get("target_projected_bike_shortage") or 0),
        int(move.get("bikes_to_move") or 0),
    )
    return min(target_acceptance, target_need)


def _annotate_optimizer_terms(
    candidate_moves: List[Dict[str, Any]],
) -> (List[Dict[str, Any]], Dict[str, int], Dict[str, int]):
    source_limits: Dict[str, int] = {}
    target_limits: Dict[str, int] = {}

    for move in candidate_moves:
        source_id = move.get("source_station_id")
        target_id = move.get("target_station_id")
        if source_id:
            source_limit = _move_source_limit(move)
            source_limits[source_id] = (
                source_limit
                if source_id not in source_limits
                else min(source_limits[source_id], source_limit)
            )
        if target_id:
            target_limit = _move_target_limit(move)
            target_limits[target_id] = (
                target_limit
                if target_id not in target_limits
                else min(target_limits[target_id], target_limit)
            )

    annotated: List[Dict[str, Any]] = []
    for move in candidate_moves:
        annotated_move = dict(move)
        desired_bikes = max(int(move.get("bikes_to_move") or 0), 0)
        source_id = move.get("source_station_id")
        target_id = move.get("target_station_id")
        source_limit = int(source_limits.get(source_id, _move_source_limit(move))) if source_id else 0
        target_limit = int(target_limits.get(target_id, _move_target_limit(move))) if target_id else 0
        upper_bound = min(desired_bikes, source_limit, target_limit)
        prompt_limit = move.get("move_size_limit_bikes")
        if prompt_limit is not None:
            upper_bound = min(upper_bound, int(prompt_limit))
        minimum_useful = min(_minimum_useful_move_size(move), upper_bound) if upper_bound > 0 else 0
        desired_for_unit = max(desired_bikes, 1)
        unit_value = round(float(move.get("benefit_score") or 0.0) / desired_for_unit, 4)

        annotated_move["optimizer_desired_bikes"] = desired_bikes
        annotated_move["optimizer_source_limit"] = source_limit
        annotated_move["optimizer_target_limit"] = target_limit
        annotated_move["optimizer_upper_bound"] = upper_bound
        annotated_move["optimizer_min_selected_bikes"] = minimum_useful
        annotated_move["optimizer_unit_value"] = unit_value
        annotated_move["optimizer_full_move_value"] = round(unit_value * desired_bikes, 2)
        annotated.append(annotated_move)

    return annotated, source_limits, target_limits


def _evaluate_move_for_plan(
    move: Dict[str, Any],
    residual_state: Dict[str, Dict[str, Any]],
    selected_pairs: set,
    selected_targets: set,
    selected_sources: set,
    avoid_reusing_same_source: bool,
    step_number: int,
) -> (Optional[Dict[str, Any]], Optional[str]):
    source_id = move.get("source_station_id")
    target_id = move.get("target_station_id")
    action = move.get("recommended_action")
    pair_key = (source_id, target_id, action)
    if not source_id or not target_id or source_id == target_id or pair_key in selected_pairs:
        return None, "duplicate_pair"

    source_state = residual_state.get(source_id)
    target_state = residual_state.get(target_id)
    if not source_state or not target_state:
        return None, "missing_state"

    if target_id in selected_targets:
        return None, "duplicate_target"
    if avoid_reusing_same_source and source_id in selected_sources:
        return None, "source_reuse_constraint"

    desired_bikes = int(move.get("optimizer_upper_bound") or move.get("bikes_to_move") or 0)
    if desired_bikes <= 0:
        return None, "no_bikes_requested"
    minimum_useful = max(int(move.get("optimizer_min_selected_bikes") or 0), 2)

    source_capacity = int(source_state.get("capacity") or 0)
    target_capacity = int(target_state.get("capacity") or 0)
    source_live_bikes = int((move.get("source_station_data") or {}).get("num_bikes_available") or 0)
    target_live_bikes = int((move.get("target_station_data") or {}).get("num_bikes_available") or 0)

    if action == "PROTECT_DOCKS":
        source_reserve = int(round(source_capacity * 0.25))
        source_available = max(int(source_state.get("bikes") or 0) - source_reserve, 0)
        target_acceptance = max(int(target_state.get("docks") or 0) - int(round(target_capacity * 0.10)), 0)
        baseline_need = max(
            int((move.get("source_station_data") or {}).get("dock_deficit") or 0),
            int(move.get("source_projected_dock_shortage") or 0),
            desired_bikes,
        )
        already_removed = max(source_live_bikes - int(source_state.get("bikes") or 0), 0)
        remaining_need = max(baseline_need - already_removed, 0)
    else:
        source_reserve = max(
            int(round(source_capacity * 0.35)),
            int(move.get("source_projected_bike_shortage") or 0),
        )
        source_available = max(int(source_state.get("bikes") or 0) - source_reserve, 0)
        target_acceptance = max(int(target_state.get("docks") or 0) - int(round(target_capacity * 0.10)), 0)
        baseline_need = max(
            int((move.get("target_station_data") or {}).get("bike_deficit") or 0),
            int(move.get("target_projected_bike_shortage") or 0),
            desired_bikes,
        )
        already_added = max(int(target_state.get("bikes") or 0) - target_live_bikes, 0)
        remaining_need = max(baseline_need - already_added, 0)

    adjusted_bikes = min(desired_bikes, source_available, target_acceptance, remaining_need)
    limit = move.get("move_size_limit_bikes")
    if limit is not None:
        adjusted_bikes = min(adjusted_bikes, int(limit))
    if adjusted_bikes < minimum_useful:
        if limit is not None and int(limit) < minimum_useful:
            return None, "move_limit_constraint"
        if source_available < minimum_useful:
            return None, "source_reserve_constraint"
        if target_acceptance < minimum_useful:
            return None, "target_absorption_constraint"
        if remaining_need < minimum_useful:
            return None, "low_remaining_need"
        return None, "low_marginal_value"

    unit_value = float(move.get("optimizer_unit_value") or 0.0)
    complexity_penalty = _optimizer_slot_cost(step_number)
    adjusted_score = round(
        (unit_value * adjusted_bikes) - complexity_penalty,
        2,
    )
    if adjusted_score <= 0:
        return None, "low_marginal_value"

    planned_move = dict(move)
    planned_move["pair_key"] = pair_key
    planned_move["bikes_to_move"] = adjusted_bikes
    planned_move["plan_adjusted_score"] = adjusted_score
    planned_move["incremental_objective"] = adjusted_score
    planned_move["step_complexity_penalty"] = round(complexity_penalty, 2)
    planned_move["step_diminishing_return_penalty"] = round(
        max(step_number - 1, 0) * DIMINISHING_RETURN_PENALTY,
        2,
    )
    planned_move["optimizer_selected_value"] = round(unit_value * adjusted_bikes, 2)
    planned_move["source_bikes_before"] = int(source_state.get("bikes") or 0)
    planned_move["target_bikes_before"] = int(target_state.get("bikes") or 0)
    planned_move["source_docks_before"] = int(source_state.get("docks") or 0)
    planned_move["target_docks_before"] = int(target_state.get("docks") or 0)
    planned_move["remaining_need_before_step"] = remaining_need
    return planned_move, None


def _apply_plan_move_to_state(move: Dict[str, Any], residual_state: Dict[str, Dict[str, Any]]) -> None:
    source_id = move.get("source_station_id")
    target_id = move.get("target_station_id")
    if not source_id or not target_id:
        return
    bikes = int(move.get("bikes_to_move") or 0)
    source_state = residual_state.get(source_id)
    target_state = residual_state.get(target_id)
    if not source_state or not target_state:
        return

    source_state["bikes"] = max(int(source_state.get("bikes") or 0) - bikes, 0)
    source_state["docks"] = min(
        int(source_state.get("capacity") or 0),
        int(source_state.get("docks") or 0) + bikes,
    )
    target_state["bikes"] = min(
        int(target_state.get("capacity") or 0),
        int(target_state.get("bikes") or 0) + bikes,
    )
    target_state["docks"] = max(int(target_state.get("docks") or 0) - bikes, 0)
    source_state["source_uses"] = int(source_state.get("source_uses") or 0) + 1
    target_state["target_uses"] = int(target_state.get("target_uses") or 0) + 1


def _describe_stopping_factors(rejection_counts: Dict[str, int]) -> List[str]:
    ranked = sorted(rejection_counts.items(), key=lambda item: item[1], reverse=True)
    return [REJECTION_REASON_LABELS.get(code, code.replace("_", " ")) for code, count in ranked if count > 0][:4]


def _optimize_move_plan_search_fallback(
    candidate_moves: List[Dict[str, Any]],
    min_steps: int = 0,
    max_steps: int = MAX_PLAN_STEPS,
    intent_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not candidate_moves:
        return {"move_plan": [], "objective_value": 0.0, "next_best_move": None, "rejection_counts": {}}

    residual_state = _initial_residual_station_state(candidate_moves)
    avoid_reusing_same_source = bool(
        ((intent_profile or {}).get("constraints") or {}).get("avoid_reusing_same_source")
    )
    best_result = {"objective_value": 0.0, "move_plan": []}

    def _is_better(candidate_objective: float, candidate_plan: List[Dict[str, Any]]) -> bool:
        best_objective = float(best_result.get("objective_value", 0.0))
        if candidate_objective > best_objective + 1e-9:
            return True
        if abs(candidate_objective - best_objective) <= 1e-9:
            return len(candidate_plan) < len(best_result.get("move_plan", []))
        return False

    def _search(
        current_plan: List[Dict[str, Any]],
        current_state: Dict[str, Dict[str, Any]],
        selected_pairs: set,
        selected_targets: set,
        selected_sources: set,
        used_indices: set,
        current_objective: float,
    ) -> None:
        nonlocal best_result
        if len(current_plan) >= min_steps and _is_better(current_objective, current_plan):
            best_result = {
                "objective_value": round(current_objective, 2),
                "move_plan": [dict(step) for step in current_plan],
            }
        if len(current_plan) >= max_steps:
            return

        for idx, move in enumerate(candidate_moves):
            if idx in used_indices:
                continue
            planned_move, _ = _evaluate_move_for_plan(
                move,
                current_state,
                selected_pairs,
                selected_targets,
                selected_sources,
                avoid_reusing_same_source,
                step_number=len(current_plan) + 1,
            )
            if not planned_move:
                continue
            next_state = deepcopy(current_state)
            _apply_plan_move_to_state(planned_move, next_state)
            next_plan = current_plan + [planned_move]
            next_pairs = set(selected_pairs)
            next_pairs.add(planned_move["pair_key"])
            next_targets = set(selected_targets)
            if planned_move.get("target_station_id"):
                next_targets.add(planned_move["target_station_id"])
            next_sources = set(selected_sources)
            if planned_move.get("source_station_id"):
                next_sources.add(planned_move["source_station_id"])
            next_used = set(used_indices)
            next_used.add(idx)
            _search(
                next_plan,
                next_state,
                next_pairs,
                next_targets,
                next_sources,
                next_used,
                current_objective + float(planned_move.get("incremental_objective") or 0.0),
            )

    _search([], residual_state, set(), set(), set(), set(), 0.0)

    final_plan = [dict(step) for step in best_result.get("move_plan", [])]
    final_state = _initial_residual_station_state(candidate_moves)
    final_pairs = set()
    final_targets = set()
    final_sources = set()
    for step_number, step in enumerate(final_plan, start=1):
        step["plan_step_number"] = step_number
        final_pairs.add(step["pair_key"])
        if step.get("target_station_id"):
            final_targets.add(step["target_station_id"])
        if step.get("source_station_id"):
            final_sources.add(step["source_station_id"])
        _apply_plan_move_to_state(step, final_state)

    rejection_counts: Dict[str, int] = {}
    next_best_move: Optional[Dict[str, Any]] = None
    for move in candidate_moves:
        planned_move, rejection_reason = _evaluate_move_for_plan(
            move,
            final_state,
            final_pairs,
            final_targets,
            final_sources,
            avoid_reusing_same_source,
            step_number=len(final_plan) + 1,
        )
        if planned_move:
            if next_best_move is None or float(planned_move.get("incremental_objective") or 0.0) > float(
                next_best_move.get("incremental_objective") or 0.0
            ):
                next_best_move = planned_move
        elif rejection_reason:
            rejection_counts[rejection_reason] = rejection_counts.get(rejection_reason, 0) + 1

    return {
        "move_plan": final_plan,
        "objective_value": round(float(best_result.get("objective_value") or 0.0), 2),
        "next_best_move": next_best_move,
        "rejection_counts": rejection_counts,
        "plan_selection_mode": "search_fallback",
    }


def _optimize_move_plan(
    candidate_moves: List[Dict[str, Any]],
    min_steps: int = 0,
    max_steps: int = MAX_PLAN_STEPS,
    intent_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not candidate_moves:
        return {
            "move_plan": [],
            "objective_value": 0.0,
            "next_best_move": None,
            "rejection_counts": {},
            "plan_selection_mode": OPTIMIZER_PLAN_SELECTION_MODE,
        }

    annotated_moves, source_limits, target_limits = _annotate_optimizer_terms(candidate_moves)
    feasible_moves = [
        move
        for move in annotated_moves
        if int(move.get("optimizer_upper_bound") or 0) >= int(move.get("optimizer_min_selected_bikes") or 0) >= 2
        and float(move.get("optimizer_unit_value") or 0.0) > 0.0
    ]
    if not feasible_moves or max_steps <= 0:
        fallback_result = _optimize_move_plan_search_fallback(
            candidate_moves,
            min_steps=min_steps,
            max_steps=max_steps,
            intent_profile=intent_profile,
        )
        fallback_result["plan_selection_mode"] = "search_fallback"
        return fallback_result

    step_cap = min(max_steps, MAX_PLAN_STEPS, len(feasible_moves))
    avoid_reusing_same_source = bool(
        ((intent_profile or {}).get("constraints") or {}).get("avoid_reusing_same_source")
    )

    try:
        move_count = len(feasible_moves)
        total_vars = move_count + (move_count * step_cap)
        objective = np.zeros(total_vars, dtype=float)
        lower_bounds = np.zeros(total_vars, dtype=float)
        upper_bounds = np.zeros(total_vars, dtype=float)
        integrality = np.ones(total_vars, dtype=int)
        constraints: List[LinearConstraint] = []

        def slot_var_index(move_idx: int, slot_idx: int) -> int:
            return move_count + (move_idx * step_cap) + slot_idx

        source_to_indices: Dict[str, List[int]] = {}
        target_to_indices: Dict[str, List[int]] = {}
        for idx, move in enumerate(feasible_moves):
            upper_bounds[idx] = int(move.get("optimizer_upper_bound") or 0)
            objective[idx] = -float(move.get("optimizer_unit_value") or 0.0)
            source_id = move.get("source_station_id")
            target_id = move.get("target_station_id")
            if source_id:
                source_to_indices.setdefault(source_id, []).append(idx)
            if target_id:
                target_to_indices.setdefault(target_id, []).append(idx)
            for slot_idx in range(step_cap):
                var_idx = slot_var_index(idx, slot_idx)
                upper_bounds[var_idx] = 1.0
                objective[var_idx] = _optimizer_slot_cost(slot_idx + 1)

        bounds = Bounds(lower_bounds, upper_bounds)

        for idx, move in enumerate(feasible_moves):
            min_selected = int(move.get("optimizer_min_selected_bikes") or 2)
            upper_bound = int(move.get("optimizer_upper_bound") or 0)

            row = np.zeros(total_vars, dtype=float)
            row[idx] = 1.0
            for slot_idx in range(step_cap):
                row[slot_var_index(idx, slot_idx)] = -upper_bound
            constraints.append(LinearConstraint(row, -np.inf, 0.0))

            row = np.zeros(total_vars, dtype=float)
            row[idx] = -1.0
            for slot_idx in range(step_cap):
                row[slot_var_index(idx, slot_idx)] = float(min_selected)
            constraints.append(LinearConstraint(row, -np.inf, 0.0))

            row = np.zeros(total_vars, dtype=float)
            for slot_idx in range(step_cap):
                row[slot_var_index(idx, slot_idx)] = 1.0
            constraints.append(LinearConstraint(row, 0.0, 1.0))

        for slot_idx in range(step_cap):
            row = np.zeros(total_vars, dtype=float)
            for move_idx in range(move_count):
                row[slot_var_index(move_idx, slot_idx)] = 1.0
            constraints.append(LinearConstraint(row, 0.0, 1.0))

        for slot_idx in range(step_cap - 1):
            row = np.zeros(total_vars, dtype=float)
            for move_idx in range(move_count):
                row[slot_var_index(move_idx, slot_idx + 1)] = 1.0
                row[slot_var_index(move_idx, slot_idx)] -= 1.0
            constraints.append(LinearConstraint(row, -np.inf, 0.0))

        if min_steps > 0:
            row = np.zeros(total_vars, dtype=float)
            for move_idx in range(move_count):
                for slot_idx in range(step_cap):
                    row[slot_var_index(move_idx, slot_idx)] = 1.0
            constraints.append(LinearConstraint(row, float(min_steps), np.inf))

        for source_id, indices in source_to_indices.items():
            row = np.zeros(total_vars, dtype=float)
            for idx in indices:
                row[idx] = 1.0
            constraints.append(
                LinearConstraint(
                    row,
                    -np.inf,
                    float(int(source_limits.get(source_id, 0))),
                )
            )
            if avoid_reusing_same_source:
                row = np.zeros(total_vars, dtype=float)
                for idx in indices:
                    for slot_idx in range(step_cap):
                        row[slot_var_index(idx, slot_idx)] = 1.0
                constraints.append(LinearConstraint(row, -np.inf, 1.0))

        for target_id, indices in target_to_indices.items():
            row = np.zeros(total_vars, dtype=float)
            for idx in indices:
                row[idx] = 1.0
            constraints.append(
                LinearConstraint(
                    row,
                    -np.inf,
                    float(int(target_limits.get(target_id, 0))),
                )
            )
            row = np.zeros(total_vars, dtype=float)
            for idx in indices:
                for slot_idx in range(step_cap):
                    row[slot_var_index(idx, slot_idx)] = 1.0
            constraints.append(LinearConstraint(row, -np.inf, 1.0))

        result = milp(
            c=objective,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": 5.0},
        )
        if not bool(result.success) or result.x is None:
            raise ValueError(str(result.message))

        solution = np.rint(np.asarray(result.x, dtype=float))
        bike_values = solution[:move_count].astype(int)
        slot_values = solution[move_count:].astype(int).reshape((move_count, step_cap))

        selected_indices = [
            idx
            for idx in range(move_count)
            if bike_values[idx] >= int(feasible_moves[idx].get("optimizer_min_selected_bikes") or 2)
            and int(slot_values[idx].sum()) > 0
        ]

        selected_moves: List[Dict[str, Any]] = []
        for idx in selected_indices:
            move = dict(feasible_moves[idx])
            move["bikes_to_move"] = int(bike_values[idx])
            move["optimizer_selected_value"] = round(
                float(move.get("optimizer_unit_value") or 0.0) * int(bike_values[idx]),
                2,
            )
            selected_moves.append(move)

        selected_moves.sort(
            key=lambda item: (
                float(item.get("optimizer_selected_value") or 0.0),
                float(item.get("benefit_score") or 0.0),
                int(item.get("bikes_to_move") or 0),
            ),
            reverse=True,
        )

        residual_state = _initial_residual_station_state(feasible_moves)
        final_plan: List[Dict[str, Any]] = []
        selected_pairs = set()
        selected_targets = set()
        selected_sources = set()
        for step_number, move in enumerate(selected_moves, start=1):
            planned_move, rejection_reason = _evaluate_move_for_plan(
                move,
                residual_state,
                selected_pairs,
                selected_targets,
                selected_sources,
                avoid_reusing_same_source,
                step_number=step_number,
            )
            if not planned_move or rejection_reason:
                continue
            planned_move["plan_step_number"] = step_number
            final_plan.append(planned_move)
            selected_pairs.add(planned_move["pair_key"])
            if planned_move.get("target_station_id"):
                selected_targets.add(planned_move["target_station_id"])
            if planned_move.get("source_station_id"):
                selected_sources.add(planned_move["source_station_id"])
            _apply_plan_move_to_state(planned_move, residual_state)

        objective_value = round(
            sum(float(step.get("incremental_objective") or 0.0) for step in final_plan),
            2,
        )

        rejection_counts: Dict[str, int] = {}
        next_best_move: Optional[Dict[str, Any]] = None
        for move in annotated_moves:
            pair_key = (
                move.get("source_station_id"),
                move.get("target_station_id"),
                move.get("recommended_action"),
            )
            if pair_key in selected_pairs:
                continue
            planned_move, rejection_reason = _evaluate_move_for_plan(
                move,
                residual_state,
                selected_pairs,
                selected_targets,
                selected_sources,
                avoid_reusing_same_source,
                step_number=len(final_plan) + 1,
            )
            if planned_move:
                if next_best_move is None or float(planned_move.get("incremental_objective") or 0.0) > float(
                    next_best_move.get("incremental_objective") or 0.0
                ):
                    next_best_move = planned_move
            elif rejection_reason:
                rejection_counts[rejection_reason] = rejection_counts.get(rejection_reason, 0) + 1

        return {
            "move_plan": final_plan,
            "objective_value": objective_value,
            "next_best_move": next_best_move,
            "rejection_counts": rejection_counts,
            "plan_selection_mode": OPTIMIZER_PLAN_SELECTION_MODE,
        }
    except Exception:
        fallback_result = _optimize_move_plan_search_fallback(
            candidate_moves,
            min_steps=min_steps,
            max_steps=max_steps,
            intent_profile=intent_profile,
        )
        fallback_result["plan_selection_mode"] = "search_fallback"
        return fallback_result


def _build_optimization_summary(
    move_plan: List[Dict[str, Any]],
    objective_value: float,
    next_best_move: Optional[Dict[str, Any]],
    rejection_counts: Dict[str, int],
    max_steps: int,
    request_type: str,
) -> Dict[str, Any]:
    binding_constraints = _describe_stopping_factors(rejection_counts)
    stopping_factors = list(binding_constraints)
    if len(move_plan) >= max_steps:
        stopping_factors.insert(0, "plan reached the operational step cap")
    if request_type == "single_rebalance_move":
        stopping_factors.insert(0, "request explicitly asked for a single move")

    if not move_plan:
        rationale = "No move cleared the optimizer's value threshold after demand, source protection, traffic, and travel costs were applied."
    elif next_best_move:
        rationale = (
            "The optimizer selected a {count}-step plan because the next available move added only marginal value "
            "after overlap, reserve, and execution costs were applied."
        ).format(count=len(move_plan))
    else:
        rationale = (
            "The optimizer selected a {count}-step plan because no additional feasible move remained once reserve, "
            "absorption, and overlap constraints were enforced."
        ).format(count=len(move_plan))

    return {
        "plan_selection_mode": OPTIMIZER_PLAN_SELECTION_MODE,
        "selected_step_count": len(move_plan),
        "objective_value": round(objective_value, 2),
        "reason_plan_size_was_optimal": rationale,
        "marginal_value_of_next_move": round(float((next_best_move or {}).get("incremental_objective") or 0.0), 2),
        "binding_constraints": binding_constraints,
        "stopping_factors": stopping_factors,
        "next_best_rejected_move": (
            {
                "recommended_action": next_best_move.get("recommended_action"),
                "source_station": next_best_move.get("source_station"),
                "target_station": next_best_move.get("target_station"),
                "bikes_to_move": next_best_move.get("bikes_to_move"),
                "travel_distance_miles": next_best_move.get("travel_distance_miles"),
                "travel_time_minutes": next_best_move.get("travel_time_minutes"),
                "plan_adjusted_score": next_best_move.get("incremental_objective"),
            }
            if next_best_move
            else None
        ),
        "rejection_counts": rejection_counts,
    }


def _summarize_move_plan(move_plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not move_plan:
        return {
            "plan_type": "monitor",
            "step_count": 0,
            "total_bikes": 0,
            "total_distance_miles": 0.0,
            "total_travel_minutes": 0,
            "distinct_source_count": 0,
            "distinct_target_count": 0,
            "summary": "Monitoring plan: no move cleared the optimizer's value threshold.",
        }

    step_count = len(move_plan)
    total_bikes = sum(int(step.get("bikes_to_move") or 0) for step in move_plan)
    total_distance_miles = round(sum(float(step.get("travel_distance_miles") or 0.0) for step in move_plan), 2)
    total_travel_minutes = int(sum(int(step.get("travel_time_minutes") or 0) for step in move_plan))
    distinct_source_count = len({step.get("source_station_id") for step in move_plan if step.get("source_station_id")})
    distinct_target_count = len({step.get("target_station_id") for step in move_plan if step.get("target_station_id")})
    if step_count == 1:
        summary = "Single-move plan: {count} bikes from {source} to {target}.".format(
            count=move_plan[0].get("bikes_to_move") or 0,
            source=move_plan[0].get("source_station") or "unknown source",
            target=move_plan[0].get("target_station") or "unknown target",
        )
    else:
        summary = (
            "Coordinated {steps}-move plan covering {targets} target stations with {bikes} bikes total."
        ).format(
            steps=step_count,
            targets=distinct_target_count,
            bikes=total_bikes,
        )
    return {
        "plan_type": "multi_move_plan" if step_count > 1 else "single_move",
        "step_count": step_count,
        "total_bikes": total_bikes,
        "total_distance_miles": total_distance_miles,
        "total_travel_minutes": total_travel_minutes,
        "distinct_source_count": distinct_source_count,
        "distinct_target_count": distinct_target_count,
        "summary": summary,
    }


def _select_worthwhile_feed_moves(
    candidate_moves: List[Dict[str, Any]],
    move_plan: List[Dict[str, Any]],
    max_limit: int = RECOMMENDED_FEED_MAX_MOVES,
) -> List[Dict[str, Any]]:
    if not candidate_moves:
        return []

    capped_limit = max(1, min(int(max_limit or RECOMMENDED_FEED_MAX_MOVES), RECOMMENDED_FEED_MAX_MOVES))
    top_score = float(candidate_moves[0].get("benefit_score") or 0.0)
    dynamic_score_floor = max(RECOMMENDED_FEED_MIN_SCORE, round(top_score * 0.28, 2))
    selected_pairs = {
        (
            step.get("source_station_id"),
            step.get("target_station_id"),
            step.get("recommended_action"),
        )
        for step in move_plan
    }

    worthwhile: List[Dict[str, Any]] = []
    target_counts: Dict[str, int] = {}
    included_pairs = set()

    def _append_if_allowed(move: Dict[str, Any]) -> bool:
        selected_move = dict(move)
        pair_key = (
            selected_move.get("source_station_id"),
            selected_move.get("target_station_id"),
            selected_move.get("recommended_action"),
        )
        if pair_key in included_pairs:
            return False
        target_id = selected_move.get("target_station_id")
        if target_id:
            count_for_target = target_counts.get(target_id, 0)
            if count_for_target >= RECOMMENDED_FEED_MAX_PER_TARGET:
                return False
            target_counts[target_id] = count_for_target + 1
        selected_move["in_current_plan"] = pair_key in selected_pairs
        worthwhile.append(selected_move)
        included_pairs.add(pair_key)
        return True

    for move in candidate_moves:
        if len(worthwhile) >= capped_limit:
            break
        pair_key = (
            move.get("source_station_id"),
            move.get("target_station_id"),
            move.get("recommended_action"),
        )
        if pair_key not in selected_pairs:
            continue
        bikes = int(move.get("bikes_to_move") or 0)
        score = float(move.get("benefit_score") or 0.0)
        if bikes < RECOMMENDED_FEED_MIN_BIKES or score < dynamic_score_floor:
            continue
        _append_if_allowed(move)

    for move in candidate_moves:
        if len(worthwhile) >= capped_limit:
            break
        bikes = int(move.get("bikes_to_move") or 0)
        score = float(move.get("benefit_score") or 0.0)
        if bikes < RECOMMENDED_FEED_MIN_BIKES:
            continue
        if score < dynamic_score_floor:
            continue
        _append_if_allowed(move)

    if worthwhile:
        return worthwhile

    fallback = candidate_moves[0]
    if int(fallback.get("bikes_to_move") or 0) >= RECOMMENDED_FEED_MIN_BIKES:
        fallback_move = dict(fallback)
        fallback_move["in_current_plan"] = (
            (
                fallback_move.get("source_station_id"),
                fallback_move.get("target_station_id"),
                fallback_move.get("recommended_action"),
            )
            in selected_pairs
        )
        return [fallback_move]
    return []


def _monitor_selected_move(
    candidate_moves: List[Dict[str, Any]],
    traffic_context: Dict[str, Any],
    move_size_limit_bikes: Optional[int],
) -> Dict[str, Any]:
    top_candidate = candidate_moves[0] if candidate_moves else {}
    return {
        "recommended_action": "MONITOR",
        "source_station": None,
        "source_station_id": None,
        "source_zone": None,
        "target_station": None,
        "target_station_id": None,
        "target_zone": None,
        "source_bikes_available": None,
        "target_bikes_available": None,
        "source_projected_bikes_90m": None,
        "target_projected_bikes_90m": None,
        "source_expected_pickups_90m": 0,
        "source_expected_returns_90m": 0,
        "target_expected_pickups_90m": 0,
        "target_expected_returns_90m": 0,
        "source_historical_direction": None,
        "target_historical_direction": None,
        "target_projected_bike_shortage": int(top_candidate.get("target_projected_bike_shortage") or 0),
        "source_projected_bike_shortage": int(top_candidate.get("source_projected_bike_shortage") or 0),
        "target_forecast_summary": top_candidate.get("target_forecast_summary"),
        "source_forecast_summary": top_candidate.get("source_forecast_summary"),
        "bikes_to_move": 0,
        "move_size_limit_bikes": move_size_limit_bikes,
        "travel_distance_miles": 0.0,
        "travel_time_minutes": 0,
        "traffic_delay_minutes": 0,
        "traffic_event_count": 0,
        "traffic_summary": traffic_context.get("summary"),
        "score_breakdown": {},
        "benefit_score": 0.0,
    }


def _fallback_single_move_reasoning(
    move: Dict[str, Any],
    weather: Dict[str, Any],
    rules: List[Dict[str, Any]],
    demand_context: Dict[str, Any],
) -> str:
    rule_names = ", ".join(rule["name"] for rule in rules[:3]) or "the active operating rules"
    window = int((demand_context.get("time_context") or {}).get("forecast_horizon_minutes") or 90)
    traffic_note = ""
    if move.get("traffic_event_count"):
        traffic_note = " The corridor currently carries {count} nearby traffic events and an estimated +{delay} minutes of delay.".format(
            count=move.get("traffic_event_count", 0),
            delay=move.get("traffic_delay_minutes", 0),
        )
    time_note = ""
    peak_label = demand_context.get("time_context", {}).get("peak_label")
    if peak_label:
        time_note = " The recommendation is cross-checked against the {peak} historical demand window.".format(
            peak=peak_label.replace("_", " ")
        )
    target_direction = move.get("target_historical_direction")
    projected_shortage = int(move.get("target_projected_bike_shortage", 0) or 0)
    live_shortage = int(move.get("target_station_data", {}).get("bike_deficit", 0) or 0)
    expected_pickups = int(move.get("target_expected_pickups_90m", 0) or 0)
    expected_returns = int(move.get("target_expected_returns_90m", 0) or 0)
    if move["recommended_action"] == "PROTECT_DOCKS":
        driver_note = " The move is being driven mainly by dock pressure and return capacity at the source station."
    elif target_direction == "draining" and projected_shortage > max(live_shortage + 3, 6):
        driver_note = " The move is being driven by both the live shortage at the target and the forecasted drain over the next {window} minutes.".format(
            window=window
        )
    elif live_shortage > 0:
        driver_note = (
            " The move is being driven mainly by the live shortage at the target. "
            "The next {window} minutes look comparatively neutral, so the system is correcting the current imbalance rather than chasing a larger demand wave."
        ).format(window=window)
    elif expected_pickups > expected_returns and projected_shortage > 0:
        driver_note = " The live shortage is modest, but the forecast still points to additional drain over the next {window} minutes.".format(
            window=window
        )
    else:
        driver_note = ""
    forecast_note = ""
    if move.get("target_forecast_summary"):
        forecast_note = " " + str(move["target_forecast_summary"])
    if move["recommended_action"] == "MONITOR":
        return (
            "The live network imbalance is mild enough that moving a truck right now would create unnecessary churn. "
            "Given {weather} and the active rules, monitoring is more efficient than forcing a low-value rebalance."
        ).format(weather=weather.get("headline", "current conditions")) + time_note + traffic_note
    if move["recommended_action"] == "PROTECT_DOCKS":
        return (
            "The best move is to pull {count} bikes out of {source} and place them at {target}. "
            "This frees dock capacity at the stressed station while shifting bikes to a nearby station that can absorb them."
        ).format(
            count=move["bikes_to_move"],
            source=move["source_station"],
            target=move["target_station"],
        ) + driver_note + time_note + forecast_note + traffic_note
    limit_note = ""
    if move.get("move_size_limit_bikes") is not None:
        limit_note = " The move size also respects the operator-provided limit of {limit} bikes.".format(
            limit=move["move_size_limit_bikes"]
        )
    return (
        "The best move is to send {count} bikes from {source} to {target}. "
        "This addresses the sharper service risk at the target, keeps travel time practical, and aligns with {rules}."
    ).format(
        count=move["bikes_to_move"],
        source=move["source_station"],
        target=move["target_station"],
        rules=rule_names,
    ) + driver_note + limit_note + time_note + forecast_note + traffic_note


def _fallback_plan_reasoning(
    move_plan: List[Dict[str, Any]],
    weather: Dict[str, Any],
    rules: List[Dict[str, Any]],
    demand_context: Dict[str, Any],
    optimization_summary: Optional[Dict[str, Any]] = None,
) -> str:
    if not move_plan:
        rationale = (
            (optimization_summary or {}).get("reason_plan_size_was_optimal")
            or "No feasible coordinated rebalance plan was found."
        )
        stopping_factors = ", ".join((optimization_summary or {}).get("stopping_factors") or [])
        if stopping_factors:
            rationale += " The main stopping factors were: {factors}.".format(factors=stopping_factors)
        return rationale + " The system therefore recommends monitoring the network for now."
    if len(move_plan) == 1:
        base_reasoning = _fallback_single_move_reasoning(move_plan[0], weather, rules, demand_context)
        rationale = (optimization_summary or {}).get("reason_plan_size_was_optimal")
        stopping_factors = ", ".join((optimization_summary or {}).get("stopping_factors") or [])
        if rationale:
            base_reasoning += " " + str(rationale)
        if stopping_factors:
            base_reasoning += " The main stopping factors were: {factors}.".format(factors=stopping_factors)
        return base_reasoning

    rule_names = ", ".join(rule["name"] for rule in rules[:3]) or "the active operating rules"
    window = int((demand_context.get("time_context") or {}).get("forecast_horizon_minutes") or 90)
    step_sentences = []
    for step in move_plan:
        step_sentences.append(
            "step {idx}: move {count} bikes from {source} to {target}".format(
                idx=step.get("plan_step_number") or "?",
                count=step.get("bikes_to_move") or 0,
                source=step.get("source_station") or "unknown source",
                target=step.get("target_station") or "unknown target",
            )
        )
    total_bikes = sum(int(step.get("bikes_to_move") or 0) for step in move_plan)
    total_targets = len({step.get("target_station_id") for step in move_plan if step.get("target_station_id")})
    weather_note = ""
    if weather.get("disruption_level") in {"medium", "high"}:
        weather_note = " Weather remains part of the prioritization because conditions are currently {level}.".format(
            level=weather.get("disruption_level")
        )
    optimizer_note = ""
    if optimization_summary and optimization_summary.get("reason_plan_size_was_optimal"):
        optimizer_note = " " + str(optimization_summary.get("reason_plan_size_was_optimal"))
    return (
        "The best response is a coordinated {steps}-move plan: {steps_text}. "
        "Taken together, these moves shift {bikes} bikes toward {targets} stressed targets while avoiding over-reliance on a single donor station. "
        "The plan is ranked over the next {window} minutes and aligns with {rules}."
    ).format(
        steps=len(move_plan),
        steps_text="; ".join(step_sentences),
        bikes=total_bikes,
        targets=total_targets,
        window=window,
        rules=rule_names,
    ) + optimizer_note + weather_note


def _build_llm_prompt(
    request: str,
    evidence: List[str],
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    candidate_moves: List[Dict[str, Any]],
    move_plan: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
    precedents: List[Dict[str, Any]],
    intent_profile: Optional[Dict[str, Any]] = None,
    optimization_summary: Optional[Dict[str, Any]] = None,
) -> str:
    time_context = demand_context.get("time_context", {})
    lines = [
        "User request:",
        request,
        "",
        "Live network context:",
        "- System: {name}".format(name=snapshot.get("system_name")),
        "- Snapshot mode: {mode}".format(mode=snapshot.get("data_mode")),
        "- Snapshot time: {time}".format(time=snapshot.get("snapshot_at")),
        "- Weather: {headline} (alerts={alerts}, disruption={level})".format(
            headline=weather.get("headline"),
            alerts=weather.get("alert_count"),
            level=weather.get("disruption_level"),
        ),
        "- Traffic: {summary}".format(
            summary=traffic_context.get("summary", "Traffic layer unavailable"),
        ),
        "- Local time: {time} ({weekday}, {peak})".format(
            time=time_context.get("local_timestamp", "unknown"),
            weekday=time_context.get("weekday_name", "unknown day"),
            peak=str(time_context.get("peak_label", "unknown")).replace("_", " "),
        ),
        "- Historical demand mode: {mode} via {source}".format(
            mode=demand_context.get("data_mode", "unknown"),
            source=demand_context.get("profile_source", "starter profile"),
        ),
        "- Total stations observed: {count}".format(
            count=snapshot.get("summary", {}).get("station_count")
        ),
    ]
    if intent_profile:
        lines.extend(
            [
                "",
                "Parsed operator intent:",
                "- Request type: {request_type}".format(
                    request_type=str(intent_profile.get("request_type", "unknown")).replace("_", " ")
                ),
                "- Preferred plan size: {plan_size}".format(
                    plan_size=int(intent_profile.get("plan_size_preference", 1) or 1)
                ),
                "- Must rank moves: {must_rank}".format(
                    must_rank="yes" if intent_profile.get("must_rank_moves") else "no"
                ),
                "- Constraint summary: {summary}".format(
                    summary=_intent_constraints_summary(intent_profile)
                ),
                "- Priority summary: {summary}".format(
                    summary=_intent_priorities_summary(intent_profile)
                ),
                "- Focus summary: {summary}".format(
                    summary=_intent_focus_summary(intent_profile)
                ),
            ]
        )
    lines.extend(["", "Candidate moves:"])
    for idx, move in enumerate(candidate_moves[:3], start=1):
        lines.append(
            "{idx}. {action}: move {count} bikes from {source} ({source_zone}) to {target} ({target_zone}); "
            "distance {distance} mi; travel {travel} min (+{traffic_delay} traffic); "
            "target 90m shortage {target_shortage}; source 90m shortage {source_shortage}; score {score}".format(
                idx=idx,
                action=move["recommended_action"],
                count=move["bikes_to_move"],
                source=move["source_station"],
                source_zone=move["source_zone"],
                target=move["target_station"],
                target_zone=move["target_zone"],
                distance=move["travel_distance_miles"],
                travel=move["travel_time_minutes"],
                traffic_delay=move.get("traffic_delay_minutes", 0),
                target_shortage=move.get("target_projected_bike_shortage", 0),
                source_shortage=move.get("source_projected_bike_shortage", 0),
                score=move["benefit_score"],
            )
        )
        if move.get("move_size_limit_bikes") is not None:
            lines.append("   Prompt move limit: {limit} bikes".format(limit=move["move_size_limit_bikes"]))
        if move.get("target_forecast_summary"):
            lines.append("   Historical forecast: " + str(move["target_forecast_summary"]))
    if move_plan:
        lines.extend(["", "Coordinated plan chosen by the scoring layer:"])
        for step in move_plan:
            lines.append(
                "- Step {idx}: {action} {count} bikes from {source} to {target} | {distance} mi | {travel} min | plan score {score}".format(
                    idx=step.get("plan_step_number", "?"),
                    action=step.get("recommended_action", "MOVE"),
                    count=step.get("bikes_to_move", 0),
                    source=step.get("source_station", "Unknown source"),
                    target=step.get("target_station", "Unknown target"),
                    distance=step.get("travel_distance_miles", 0),
                    travel=step.get("travel_time_minutes", 0),
                    score=step.get("plan_adjusted_score", step.get("benefit_score", 0)),
                )
            )
    if optimization_summary:
        lines.extend(
            [
                "",
                "Optimization summary:",
                "- Plan selection mode: optimization",
                "- Selected step count: {count}".format(
                    count=optimization_summary.get("selected_step_count", len(move_plan))
                ),
                "- Objective value: {value}".format(
                    value=optimization_summary.get("objective_value", 0)
                ),
                "- Plan-size rationale: {reason}".format(
                    reason=optimization_summary.get("reason_plan_size_was_optimal", "No rationale available")
                ),
                "- Marginal next move value: {value}".format(
                    value=optimization_summary.get("marginal_value_of_next_move", 0)
                ),
                "- Binding constraints: {items}".format(
                    items=", ".join(optimization_summary.get("binding_constraints") or ["none"])
                ),
                "- Stopping factors: {items}".format(
                    items=", ".join(optimization_summary.get("stopping_factors") or ["none"])
                ),
            ]
        )
    if evidence:
        lines.extend(["", "Additional evidence:"])
        for item in evidence[:5]:
            lines.append("- {item}".format(item=item))
    if rules:
        lines.extend(["", "Applicable operating rules:"])
        for rule in rules[:5]:
            lines.append("- {name}: {description}".format(name=rule["name"], description=rule.get("description", "")))
    if precedents:
        lines.extend(["", "Relevant precedent decisions:"])
        for precedent in precedents[:3]:
            lines.append(
                "- {decision}: {source} -> {target} | {reasoning}".format(
                    decision=precedent.get("decision", "UNKNOWN"),
                    source=precedent.get("source_station", "Unknown source"),
                    target=precedent.get("target_station", "Unknown target"),
                    reasoning=precedent.get("reasoning", ""),
                )
            )
    lines.extend(
        [
            "",
            "Return valid JSON only with these keys:",
            'decision, confidence, reasoning, rule_names_used',
            "Allowed decision values: REBALANCE_NOW, PROTECT_DOCKS, MONITOR, HOLD",
        ]
    )
    return "\n".join(lines)


def _run_llm_decision(
    request: str,
    evidence: List[str],
    snapshot: Dict[str, Any],
    weather: Dict[str, Any],
    traffic_context: Dict[str, Any],
    demand_context: Dict[str, Any],
    candidate_moves: List[Dict[str, Any]],
    move_plan: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
    precedents: List[Dict[str, Any]],
    intent_profile: Optional[Dict[str, Any]] = None,
    optimization_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    system_prompt = (
        "You are a bike-share operations copilot. "
        "A first LLM pass has already parsed the user's request into structured planning intent. "
        "Use the supplied intent, graph-derived candidate moves, operating rules, and precedent decisions to explain the chosen action or coordinated plan. "
        "Be concise, operational, and grounded in the supplied structured result."
    )
    llm_prompt = _build_llm_prompt(
        request=request,
        evidence=evidence,
        snapshot=snapshot,
        weather=weather,
        traffic_context=traffic_context,
        demand_context=demand_context,
        candidate_moves=candidate_moves,
        move_plan=move_plan,
        rules=rules,
        precedents=precedents,
        intent_profile=intent_profile,
        optimization_summary=optimization_summary,
    )
    parsed = {}
    holder: Dict[str, Any] = {"raw": None, "error": None}

    def _invoke_llm() -> None:
        try:
            holder["raw"] = run_json_prompt(system_prompt, llm_prompt)
        except Exception as exc:  # pragma: no cover - defensive path
            holder["error"] = exc

    worker = Thread(target=_invoke_llm, daemon=True)
    worker.start()
    worker.join(timeout=LLM_FALLBACK_TIMEOUT_SECONDS)
    if not worker.is_alive() and holder.get("raw"):
        parsed = _extract_json_block(holder["raw"]) or {}

    selected_move = move_plan[0] if move_plan else {"recommended_action": "MONITOR"}
    decision = parsed.get("decision")
    if not move_plan:
        decision = "MONITOR"
    elif decision not in DECISION_VOCAB:
        decision = selected_move["recommended_action"]

    reasoning = parsed.get("reasoning")
    if not move_plan:
        reasoning = None
    if move_plan and len(move_plan) > 1:
        reasoning_text = str(reasoning or "").lower()
        if not any(
            token in reasoning_text
            for token in ("coordinated", "plan", "step 2", "step two", "moves", "multi")
        ):
            reasoning = None

    return {
        "decision": decision,
        "confidence": _normalize_confidence(parsed.get("confidence")),
        "reasoning": reasoning
        or _fallback_plan_reasoning(
            move_plan,
            weather,
            rules,
            demand_context,
            optimization_summary=optimization_summary,
        ),
        "rule_names_used": parsed.get("rule_names_used") or [rule["name"] for rule in rules[:3]],
        "fallback_mode": not bool(parsed),
    }


def get_live_overview() -> Dict[str, Any]:
    snapshot = get_live_station_snapshot()
    weather = get_weather_context()
    traffic = get_traffic_context()
    demand = build_demand_context(snapshot, weather)
    return {
        "snapshot": snapshot,
        "weather": weather,
        "traffic": traffic,
        "demand": demand,
        "scenario_starters": build_dynamic_scenario_starters(snapshot, weather),
    }


def get_recommended_moves_feed(limit: int = RECOMMENDED_FEED_MAX_MOVES) -> Dict[str, Any]:
    limit = max(1, min(int(limit or RECOMMENDED_FEED_MAX_MOVES), RECOMMENDED_FEED_MAX_MOVES))
    request = "Look over the system and surface the strongest rebalancing opportunities right now."
    evidence: List[str] = []
    intent_profile = _default_intent_profile(request, evidence)
    intent_profile["request_type"] = "network_assessment"
    intent_profile["plan_size_preference"] = min(max(int(intent_profile.get("plan_size_preference", 3) or 3), 3), MAX_PLAN_STEPS)
    intent_profile["must_rank_moves"] = True

    tags = extract_tags_from_request(request, evidence, intent_profile=intent_profile)
    move_size_limit_bikes = (intent_profile.get("constraints") or {}).get("max_move_size_bikes")
    plan_request = _plan_request_profile(request, evidence, intent_profile=intent_profile)
    snapshot = get_live_station_snapshot()
    weather = get_weather_context()
    traffic_context = get_traffic_context()
    demand_context = build_demand_context(snapshot, weather)
    station_forecasts = {
        station["station_id"]: forecast_station_demand(station, demand_context)
        for station in snapshot.get("stations", [])
        if station.get("station_id")
    }
    sync_live_context_graph(snapshot, weather, traffic_context, demand_context, station_forecasts)

    candidate_moves = _candidate_moves(
        request,
        snapshot,
        weather,
        tags,
        traffic_context,
        demand_context,
        station_forecasts,
        move_size_limit_bikes,
        intent_profile=intent_profile,
    )
    if not candidate_moves:
        plan_summary = {"plan_type": "monitor", "summary": "Monitoring feed: no strong rebalance opportunities are justified right now."}
        optimization_summary = {
            "selected_step_count": 0,
            "objective_value": 0.0,
            "reason_plan_size_was_optimal": "No move cleared the optimizer's value threshold.",
            "marginal_value_of_next_move": 0.0,
            "binding_constraints": [],
            "stopping_factors": ["low system-wide marginal value"],
        }
        ai_breakdown = _run_recommended_feed_breakdown(
            plan_summary=plan_summary,
            move_plan_steps=[],
            top_moves=[],
            weather=weather,
            traffic_context=traffic_context,
            demand_context=demand_context,
            optimization_summary=optimization_summary,
        )
        return {
            "snapshot_at": snapshot.get("snapshot_at"),
            "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "request_type": "network_assessment",
            "plan_selection_mode": OPTIMIZER_PLAN_SELECTION_MODE,
            "time_context": demand_context.get("time_context"),
            "traffic": {
                "provider": traffic_context.get("provider"),
                "enabled": traffic_context.get("enabled"),
                "data_mode": traffic_context.get("data_mode"),
                "summary": traffic_context.get("summary"),
                "metro_event_count": traffic_context.get("metro_event_count"),
                "severe_event_count": traffic_context.get("severe_event_count"),
            },
            "weather": {
                "headline": weather.get("headline"),
                "disruption_level": weather.get("disruption_level"),
                "alert_count": weather.get("alert_count"),
                "temperature_f": weather.get("temperature_f"),
            },
            "plan_type": "monitor",
            "plan_summary": plan_summary.get("summary"),
            "plan_step_count": 0,
            "move_plan_steps": [],
            "top_moves": [],
            "optimization_summary": optimization_summary,
            "ai_breakdown": ai_breakdown,
        }

    max_steps = min(plan_request.get("max_steps", MAX_PLAN_STEPS), MAX_PLAN_STEPS)
    optimization_result = _optimize_move_plan(
        candidate_moves,
        min_steps=plan_request.get("min_steps", 0),
        max_steps=max_steps,
        intent_profile=intent_profile,
    )
    move_plan = optimization_result.get("move_plan") or []
    if float(optimization_result.get("objective_value") or 0.0) < MONITOR_OBJECTIVE_THRESHOLD:
        move_plan = []
        optimization_result["next_best_move"] = candidate_moves[0] if candidate_moves else None
        rejection_counts = dict(optimization_result.get("rejection_counts") or {})
        rejection_counts["low_marginal_value"] = rejection_counts.get("low_marginal_value", 0) + max(len(candidate_moves), 1)
        optimization_result["rejection_counts"] = rejection_counts

    optimization_summary = _build_optimization_summary(
        move_plan=move_plan,
        objective_value=float(optimization_result.get("objective_value") or 0.0),
        next_best_move=optimization_result.get("next_best_move"),
        rejection_counts=optimization_result.get("rejection_counts") or {},
        max_steps=max_steps,
        request_type=intent_profile.get("request_type", "network_assessment"),
    )
    plan_summary = _summarize_move_plan(move_plan)

    worthwhile_moves = _select_worthwhile_feed_moves(candidate_moves, move_plan, max_limit=limit)
    top_moves: List[Dict[str, Any]] = []
    for idx, move in enumerate(worthwhile_moves, start=1):
        top_moves.append(
            {
                "rank": idx,
                "recommended_action": move.get("recommended_action"),
                "source_station": move.get("source_station"),
                "source_station_id": move.get("source_station_id"),
                "source_zone": move.get("source_zone"),
                "target_station": move.get("target_station"),
                "target_station_id": move.get("target_station_id"),
                "target_zone": move.get("target_zone"),
                "bikes_to_move": move.get("bikes_to_move"),
                "travel_distance_miles": move.get("travel_distance_miles"),
                "travel_time_minutes": move.get("travel_time_minutes"),
                "traffic_delay_minutes": move.get("traffic_delay_minutes"),
                "traffic_event_count": move.get("traffic_event_count"),
                "benefit_score": move.get("benefit_score"),
                "target_projected_bike_shortage": move.get("target_projected_bike_shortage"),
                "source_projected_bike_shortage": move.get("source_projected_bike_shortage"),
                "target_historical_direction": move.get("target_historical_direction"),
                "in_current_plan": bool(move.get("in_current_plan")),
            }
        )

    move_plan_steps = []
    for step in move_plan:
        move_plan_steps.append(
            {
                "step_number": step.get("plan_step_number"),
                "recommended_action": step.get("recommended_action"),
                "source_station": step.get("source_station"),
                "source_zone": step.get("source_zone"),
                "target_station": step.get("target_station"),
                "target_zone": step.get("target_zone"),
                "bikes_to_move": step.get("bikes_to_move"),
                "travel_distance_miles": step.get("travel_distance_miles"),
                "travel_time_minutes": step.get("travel_time_minutes"),
                "traffic_delay_minutes": step.get("traffic_delay_minutes"),
                "plan_adjusted_score": step.get("plan_adjusted_score", step.get("benefit_score")),
            }
        )

    ai_breakdown = _run_recommended_feed_breakdown(
        plan_summary=plan_summary,
        move_plan_steps=move_plan_steps,
        top_moves=top_moves,
        weather=weather,
        traffic_context=traffic_context,
        demand_context=demand_context,
        optimization_summary=optimization_summary,
    )

    return {
        "snapshot_at": snapshot.get("snapshot_at"),
        "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "request_type": intent_profile.get("request_type"),
        "plan_selection_mode": optimization_result.get("plan_selection_mode", OPTIMIZER_PLAN_SELECTION_MODE),
        "time_context": demand_context.get("time_context"),
        "traffic": {
            "provider": traffic_context.get("provider"),
            "enabled": traffic_context.get("enabled"),
            "data_mode": traffic_context.get("data_mode"),
            "summary": traffic_context.get("summary"),
            "metro_event_count": traffic_context.get("metro_event_count"),
            "severe_event_count": traffic_context.get("severe_event_count"),
        },
        "weather": {
            "headline": weather.get("headline"),
            "disruption_level": weather.get("disruption_level"),
            "alert_count": weather.get("alert_count"),
            "temperature_f": weather.get("temperature_f"),
        },
        "plan_type": plan_summary.get("plan_type"),
        "plan_summary": plan_summary.get("summary"),
        "plan_step_count": plan_summary.get("step_count"),
        "plan_total_bikes": plan_summary.get("total_bikes"),
        "plan_total_distance_miles": plan_summary.get("total_distance_miles"),
        "plan_total_travel_minutes": plan_summary.get("total_travel_minutes"),
        "move_plan_steps": move_plan_steps,
        "top_moves": top_moves,
        "optimization_summary": optimization_summary,
        "ai_breakdown": ai_breakdown,
    }


def decide(request: str, evidence: Optional[List[str]] = None, actor_id: str = "api_user") -> Dict[str, Any]:
    evidence = evidence or []
    intent_profile = parse_request_intent(request, evidence)
    tags = extract_tags_from_request(request, evidence, intent_profile=intent_profile)
    move_size_limit_bikes = (intent_profile.get("constraints") or {}).get("max_move_size_bikes")
    plan_request = _plan_request_profile(request, evidence, intent_profile=intent_profile)
    snapshot = get_live_station_snapshot()
    weather = get_weather_context()
    traffic_context = get_traffic_context()
    demand_context = build_demand_context(snapshot, weather)
    station_forecasts = {
        station["station_id"]: forecast_station_demand(station, demand_context)
        for station in snapshot.get("stations", [])
        if station.get("station_id")
    }
    sync_live_context_graph(snapshot, weather, traffic_context, demand_context, station_forecasts)
    rules = query_rules_by_tags(tags)
    candidate_moves = _candidate_moves(
        request,
        snapshot,
        weather,
        tags,
        traffic_context,
        demand_context,
        station_forecasts,
        move_size_limit_bikes,
        intent_profile=intent_profile,
    )

    if not candidate_moves:
        fallback_move = {
            "recommended_action": "MONITOR",
            "source_station": None,
            "source_station_id": None,
            "source_zone": None,
            "target_station": None,
            "target_station_id": None,
            "target_zone": None,
            "bikes_to_move": 0,
            "move_size_limit_bikes": _extract_prompt_move_limit(" ".join([request] + evidence)),
            
            "travel_distance_miles": 0.0,
            "travel_time_minutes": 0,
            "benefit_score": 0.0,
        }
        candidate_moves = [fallback_move]

    max_steps = min(plan_request.get("max_steps", MAX_PLAN_STEPS), MAX_PLAN_STEPS)
    optimization_result = _optimize_move_plan(
        candidate_moves,
        min_steps=plan_request.get("min_steps", 1),
        max_steps=max_steps,
        intent_profile=intent_profile,
    )
    move_plan = optimization_result.get("move_plan") or []
    request_type = intent_profile.get("request_type", "network_assessment")
    if (
        request_type != "single_rebalance_move"
        and float(optimization_result.get("objective_value") or 0.0) < MONITOR_OBJECTIVE_THRESHOLD
    ):
        move_plan = []
        optimization_result["next_best_move"] = candidate_moves[0] if candidate_moves else None
        rejection_counts = dict(optimization_result.get("rejection_counts") or {})
        rejection_counts["low_marginal_value"] = rejection_counts.get("low_marginal_value", 0) + max(len(candidate_moves), 1)
        optimization_result["rejection_counts"] = rejection_counts
    optimization_summary = _build_optimization_summary(
        move_plan=move_plan,
        objective_value=float(optimization_result.get("objective_value") or 0.0),
        next_best_move=optimization_result.get("next_best_move"),
        rejection_counts=optimization_result.get("rejection_counts") or {},
        max_steps=max_steps,
        request_type=request_type,
    )
    plan_summary = _summarize_move_plan(move_plan)
    selected_move = (
        move_plan[0]
        if move_plan
        else _monitor_selected_move(candidate_moves, traffic_context, move_size_limit_bikes)
    )
    active_rules = _active_rules_for_plan(rules, move_plan, weather, demand_context)
    precedents = search_similar_decisions(
        request,
        top_k=5,
        request_type=intent_profile.get("request_type"),
        source_zone=selected_move.get("source_zone"),
        target_zone=selected_move.get("target_zone"),
        peak_label=demand_context.get("time_context", {}).get("peak_label"),
        selected_step_count=len(move_plan),
        traffic_event_count=selected_move.get("traffic_event_count"),
        weather_disruption_level=weather.get("disruption_level"),
        decision=selected_move.get("recommended_action"),
    )
    llm_result = _run_llm_decision(
        request=request,
        evidence=evidence,
        snapshot=snapshot,
        weather=weather,
        traffic_context=traffic_context,
        demand_context=demand_context,
        candidate_moves=candidate_moves,
        move_plan=move_plan,
        rules=active_rules,
        precedents=precedents,
        intent_profile=intent_profile,
        optimization_summary=optimization_summary,
    )

    decision_id = "dec-" + uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    payload = {
        "prompt": request,
        "decision": llm_result["decision"],
        "response": llm_result["decision"],
        "confidence": llm_result["confidence"],
        "reasoning": llm_result["reasoning"],
        "decision_domain": "bike_share_rebalancing",
        "case_type": "runtime_mobility_decision",
        "seed_source": "runtime_mobility_rebalancing",
        "created_at": created_at,
        "weather_headline": weather.get("headline"),
        "weather_disruption_level": weather.get("disruption_level"),
        "traffic_summary": selected_move.get("traffic_summary"),
        "traffic_delay_minutes": selected_move.get("traffic_delay_minutes"),
        "traffic_event_count": selected_move.get("traffic_event_count"),
        "local_timestamp": demand_context.get("time_context", {}).get("local_timestamp"),
        "peak_label": demand_context.get("time_context", {}).get("peak_label"),
        "weekday_name": demand_context.get("time_context", {}).get("weekday_name"),
        "demand_data_mode": demand_context.get("data_mode"),
        "demand_profile_source": demand_context.get("profile_source"),
        "demand_model_display_name": demand_context.get("model_display_name"),
        "demand_model_family": demand_context.get("model_family"),
        "target_projected_bike_shortage": selected_move.get("target_projected_bike_shortage"),
        "source_projected_bike_shortage": selected_move.get("source_projected_bike_shortage"),
        "source_station": selected_move.get("source_station"),
        "target_station": selected_move.get("target_station"),
        "source_zone": selected_move.get("source_zone"),
        "target_zone": selected_move.get("target_zone"),
        "bikes_to_move": selected_move.get("bikes_to_move"),
        "move_size_limit_bikes": selected_move.get("move_size_limit_bikes"),
        "plan_type": plan_summary.get("plan_type"),
        "plan_selection_mode": optimization_result.get("plan_selection_mode", OPTIMIZER_PLAN_SELECTION_MODE),
        "plan_step_count": plan_summary.get("step_count"),
        "plan_total_bikes": plan_summary.get("total_bikes"),
        "plan_total_distance_miles": plan_summary.get("total_distance_miles"),
        "plan_total_travel_minutes": plan_summary.get("total_travel_minutes"),
        "plan_distinct_source_count": plan_summary.get("distinct_source_count"),
        "plan_distinct_target_count": plan_summary.get("distinct_target_count"),
        "plan_summary": plan_summary.get("summary"),
        "intent_request_type": intent_profile.get("request_type"),
        "intent_parse_status": intent_profile.get("intent_parse_status"),
        "intent_plan_size_preference": intent_profile.get("plan_size_preference"),
        "intent_must_rank_moves": intent_profile.get("must_rank_moves"),
        "intent_parser_mode": intent_profile.get("parser_mode"),
        "intent_focus_summary": _intent_focus_summary(intent_profile),
        "intent_priorities_summary": _intent_priorities_summary(intent_profile),
        "intent_constraints_summary": _intent_constraints_summary(intent_profile),
        "optimizer_objective_value": optimization_summary.get("objective_value"),
        "optimizer_selected_step_count": optimization_summary.get("selected_step_count"),
        "optimizer_reason_plan_size": optimization_summary.get("reason_plan_size_was_optimal"),
        "optimizer_marginal_value_next_move": optimization_summary.get("marginal_value_of_next_move"),
        "optimizer_binding_constraints": optimization_summary.get("binding_constraints"),
        "optimizer_stopping_factors": optimization_summary.get("stopping_factors"),
        "travel_distance_miles": selected_move.get("travel_distance_miles"),
        "travel_time_minutes": selected_move.get("travel_time_minutes"),
        "benefit_score": selected_move.get("benefit_score"),
        "tags": tags,
    }
    create_decision(decision_id, payload)
    create_actor(
        actor_id,
        {
            "role": "mobility_operator",
            "last_seen": created_at,
        },
    )
    link_actor_made_decision(actor_id, decision_id)

    for idx, item in enumerate(evidence[:8], start=1):
        evidence_id = "{decision_id}-evidence-{idx}".format(decision_id=decision_id, idx=idx)
        create_evidence(evidence_id, {"description": item, "decision_domain": "bike_share_rebalancing"})
        link_decision_justified_by_evidence(decision_id, evidence_id)

    for rule in active_rules:
        if rule.get("id"):
            link_decision_follows_rule(decision_id, rule["id"])

    persist_decision_trace_graph(
        decision_id=decision_id,
        snapshot=snapshot,
        weather=weather,
        traffic_context=traffic_context,
        demand_context=demand_context,
        selected_move=selected_move,
        candidate_moves=candidate_moves,
        move_plan=move_plan,
        intent_profile=intent_profile,
        optimization_summary=optimization_summary,
    )

    simplified_candidates = []
    for move in candidate_moves:
        selected_for_plan = any(
            move.get("source_station_id") == step.get("source_station_id")
            and move.get("target_station_id") == step.get("target_station_id")
            and move.get("recommended_action") == step.get("recommended_action")
            for step in move_plan
        )
        simplified_candidates.append(
            {
                "recommended_action": move.get("recommended_action"),
                "source_station": move.get("source_station"),
                "source_zone": move.get("source_zone"),
                "target_station": move.get("target_station"),
                "target_zone": move.get("target_zone"),
                "bikes_to_move": move.get("bikes_to_move"),
                "move_size_limit_bikes": move.get("move_size_limit_bikes"),
                "travel_distance_miles": move.get("travel_distance_miles"),
                "travel_time_minutes": move.get("travel_time_minutes"),
                "traffic_delay_minutes": move.get("traffic_delay_minutes"),
                "traffic_event_count": move.get("traffic_event_count"),
                "target_projected_bike_shortage": move.get("target_projected_bike_shortage"),
                "source_projected_bike_shortage": move.get("source_projected_bike_shortage"),
                "target_historical_direction": move.get("target_historical_direction"),
                "source_historical_direction": move.get("source_historical_direction"),
                "score_breakdown": move.get("score_breakdown"),
                "benefit_score": move.get("benefit_score"),
                "selected_for_plan": selected_for_plan,
            }
        )

    move_plan_steps = []
    for step in move_plan:
        move_plan_steps.append(
            {
                "step_number": step.get("plan_step_number"),
                "recommended_action": step.get("recommended_action"),
                "source_station": step.get("source_station"),
                "source_zone": step.get("source_zone"),
                "target_station": step.get("target_station"),
                "target_zone": step.get("target_zone"),
                "bikes_to_move": step.get("bikes_to_move"),
                "travel_distance_miles": step.get("travel_distance_miles"),
                "travel_time_minutes": step.get("travel_time_minutes"),
                "traffic_delay_minutes": step.get("traffic_delay_minutes"),
                "target_projected_bike_shortage": step.get("target_projected_bike_shortage"),
                "source_projected_bike_shortage": step.get("source_projected_bike_shortage"),
                "plan_adjusted_score": step.get("plan_adjusted_score", step.get("benefit_score")),
            }
        )

    return {
        "decision_id": decision_id,
        "decision": llm_result["decision"],
        "confidence": llm_result["confidence"],
        "reasoning": llm_result["reasoning"],
        "request_type": intent_profile.get("request_type"),
        "intent_parse_status": intent_profile.get("intent_parse_status"),
        "recommended_action": llm_result["decision"],
        "plan_type": plan_summary.get("plan_type"),
        "plan_selection_mode": optimization_result.get("plan_selection_mode", OPTIMIZER_PLAN_SELECTION_MODE),
        "plan_step_count": plan_summary.get("step_count"),
        "plan_total_bikes": plan_summary.get("total_bikes"),
        "plan_total_distance_miles": plan_summary.get("total_distance_miles"),
        "plan_total_travel_minutes": plan_summary.get("total_travel_minutes"),
        "plan_distinct_source_count": plan_summary.get("distinct_source_count"),
        "plan_distinct_target_count": plan_summary.get("distinct_target_count"),
        "plan_summary": plan_summary.get("summary"),
        "plan_summary_details": plan_summary,
        "optimization_summary": optimization_summary,
        "move_plan_steps": move_plan_steps,
        "source_station": selected_move.get("source_station"),
        "target_station": selected_move.get("target_station"),
        "source_zone": selected_move.get("source_zone"),
        "target_zone": selected_move.get("target_zone"),
        "source_bikes_available": selected_move.get("source_bikes_available"),
        "target_bikes_available": selected_move.get("target_bikes_available"),
        "source_projected_bikes_90m": selected_move.get("source_projected_bikes_90m"),
        "target_projected_bikes_90m": selected_move.get("target_projected_bikes_90m"),
        "source_expected_pickups_90m": selected_move.get("source_expected_pickups_90m"),
        "source_expected_returns_90m": selected_move.get("source_expected_returns_90m"),
        "target_expected_pickups_90m": selected_move.get("target_expected_pickups_90m"),
        "target_expected_returns_90m": selected_move.get("target_expected_returns_90m"),
        "source_historical_direction": selected_move.get("source_historical_direction"),
        "target_historical_direction": selected_move.get("target_historical_direction"),
        "score_breakdown": selected_move.get("score_breakdown"),
        "bikes_to_move": selected_move.get("bikes_to_move"),
        "move_size_limit_bikes": selected_move.get("move_size_limit_bikes"),
        "travel_distance_miles": selected_move.get("travel_distance_miles"),
        "travel_time_minutes": selected_move.get("travel_time_minutes"),
        "weather_summary": weather.get("headline"),
        "active_alerts": weather.get("alert_count"),
        "traffic_summary": selected_move.get("traffic_summary"),
        "traffic_delay_minutes": selected_move.get("traffic_delay_minutes"),
        "traffic_event_count": selected_move.get("traffic_event_count"),
        "traffic_data_mode": traffic_context.get("data_mode"),
        "time_context": demand_context.get("time_context"),
        "demand_data_mode": demand_context.get("data_mode"),
        "demand_profile_source": demand_context.get("profile_source"),
        "demand_model_display_name": demand_context.get("model_display_name"),
        "demand_model_family": demand_context.get("model_family"),
        "target_forecast_summary": selected_move.get("target_forecast_summary"),
        "source_forecast_summary": selected_move.get("source_forecast_summary"),
        "forecast_horizon_minutes": demand_context.get("time_context", {}).get("forecast_horizon_minutes"),
        "target_projected_bike_shortage": selected_move.get("target_projected_bike_shortage"),
        "source_projected_bike_shortage": selected_move.get("source_projected_bike_shortage"),
        "rules_considered": len(rules),
        "rules_used_count": len(active_rules),
        "precedents_found": len(precedents),
        "used_precedents": bool(precedents),
        "candidate_moves": simplified_candidates,
        "rules_details": active_rules,
        "precedents_details": precedents,
        "intent_profile": intent_profile,
        "live_snapshot_excerpt": {
            "system_name": snapshot.get("system_name"),
            "data_mode": snapshot.get("data_mode"),
            "snapshot_at": snapshot.get("snapshot_at"),
            "intent_profile": intent_profile,
            "traffic": {
                "provider": traffic_context.get("provider"),
                "data_mode": traffic_context.get("data_mode"),
                "summary": traffic_context.get("summary"),
                "metro_event_count": traffic_context.get("metro_event_count"),
            },
            "demand": {
                "data_mode": demand_context.get("data_mode"),
                "profile_source": demand_context.get("profile_source"),
                "model_display_name": demand_context.get("model_display_name"),
                "model_family": demand_context.get("model_family"),
                "time_context": demand_context.get("time_context"),
            },
            "top_shortage_stations": snapshot.get("top_shortage_stations", [])[:3],
            "top_surplus_stations": snapshot.get("top_surplus_stations", [])[:3],
        },
        "fallback_mode": llm_result["fallback_mode"],
    }
