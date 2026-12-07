"""Decides which agents a request needs, from its intent and preferences. No model call, so it adds no latency.

- ``recipe``: the profile is enough. Recipes aren't retrieved from the index, so no restaurant agents run.
- ``restaurant``: profile, retrieval, the food style analysis, and nutrition if the user has dietary restrictions.
- ``both``: as ``restaurant``, plus the trend analysis.

``None`` means "no routing": all six tasks run, as in the lab design. The recommendation report is also scoped to the
route, so a recipe request gets only recipes and a restaurant request only restaurants.
"""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

ROUTES = ("restaurant", "recipe", "both")

SCOPE_BY_ROUTE = {
    "restaurant": "Write only the restaurants section. Do not include recipes.",
    "recipe": "Write only the recipes section. Do not include restaurants.",
    "both": "Write both sections: restaurants and recipes.",
}

# Task keys that each route runs, in the lab's order. Dependencies are resolved by the workflow, not here.
_BASE_BY_ROUTE = {
    "recipe": ("generate_profile", "generate_recommendations", "check_fit"),
    "restaurant": ("generate_profile", "retrieve_candidates", "analyze_food_styles", "generate_recommendations", "check_fit"),
    "both": (
        "generate_profile",
        "retrieve_candidates",
        "analyze_food_styles",
        "analyze_trends",
        "generate_recommendations",
        "check_fit",
    ),
}


def route_for_intent(intent: str) -> str:
    """The route for a chat intent. Anything that isn't a recommendation intent is treated as ``both``."""
    return intent if intent in ROUTES else "both"


def has_dietary_restrictions(preferences: Optional[Mapping]) -> bool:
    return bool((preferences or {}).get("dietary_restrictions"))


def tasks_for(route: str, preferences: Optional[Mapping] = None) -> Tuple[str, ...]:
    """The task keys a route runs. Nutrition is added only when the user has dietary restrictions."""
    if route not in _BASE_BY_ROUTE:
        raise ValueError(f"Unknown route '{route}'. Expected one of {', '.join(ROUTES)}.")
    keys = list(_BASE_BY_ROUTE[route])
    if route != "recipe" and has_dietary_restrictions(preferences):
        keys.append("evaluate_nutrition")
    return tuple(keys)
