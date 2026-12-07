"""Turn a chat message into structured food preferences (module 3, lab 3)."""

from __future__ import annotations

import json
from typing import Any, Dict

from ..llm import ChatLLM
from ..ingestion.extraction import _strip_code_fences

PREFERENCE_PROMPT = """You are a preference extractor for a food recommendation system.

Extract the user's preferences and return JSON with these keys:
- favorite_cuisines: list of cuisines mentioned, e.g. ["Italian", "Thai"]
- dietary_restrictions: list of dietary needs, e.g. ["vegetarian", "gluten-free"]
- dining_occasion: type of dining, e.g. "casual", "fine dining", "quick bite", or "not specified"
- price_range: "$", "$$", "$$$" or "$$$$", or "not specified"
- flavor_preferences: list of flavors, e.g. ["spicy", "sweet"]
- other_preferences: any other relevant details, or ""

If a field isn't mentioned, use an empty list or "not specified".
Respond with ONLY valid JSON."""

EMPTY_PREFERENCES: Dict[str, Any] = {
    "favorite_cuisines": [],
    "dietary_restrictions": [],
    "dining_occasion": "not specified",
    "price_range": "not specified",
    "flavor_preferences": [],
    "other_preferences": "",
}


def extract_preferences(message: str, llm: ChatLLM) -> Dict[str, Any]:
    """Return the preference dict for ``message``. If the model's reply isn't valid JSON, return empty preferences."""
    reply = llm.chat(PREFERENCE_PROMPT, message)
    try:
        parsed = json.loads(_strip_code_fences(reply))
    except (json.JSONDecodeError, TypeError):
        return dict(EMPTY_PREFERENCES)
    if not isinstance(parsed, dict):
        return dict(EMPTY_PREFERENCES)
    return {**EMPTY_PREFERENCES, **parsed}
