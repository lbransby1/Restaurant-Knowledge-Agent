"""Prompt templates. Kept separate from logic so they can be versioned and reviewed."""

from __future__ import annotations

from typing import Tuple

# One-shot example: the "Mar de Cortez" paragraph and its expected output.
EXAMPLE_PARAGRAPH = (
    "Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, **casual taqueria** "
    "specializing in **Baja-style seafood**. With a **4.2/5** rating, it captures the salt-air energy "
    "of the coast through its signature beer-battered snapper tacos and zesty octopus ceviche, making "
    "it a premier spot for open-air dining near the pier. Price range: $"
)

EXAMPLE_OUTPUT = """{
    "name": "Mar de Cortez",
    "location": "Santa Monica",
    "type": "casual taqueria",
    "food_style": "Baja-style seafood",
    "rating": 4.2,
    "price_range": 1,
    "signatures": [
        "beer-battered snapper tacos",
        "zesty octopus ceviche"
    ],
    "vibe": "salt-air energy",
    "environment": "a premier sun-drenched spot for open-air dining near the pier.",
    "shortcomings": []
}"""

_EXTRACTION_SYSTEM = """You are a precise data extraction assistant.
You convert a free-text restaurant description into a single JSON object.

Rules:
- Output ONLY the JSON object. No prose, no Markdown code fences, no comments.
- Use exactly these keys: name, location, type, food_style, rating, price_range,
  signatures, vibe, environment, shortcomings.
- name, location, type, food_style, environment: strings taken from the description.
- rating: a number from 0 to 5 (e.g. "4.5/5" -> 4.5). Use null if not stated.
- price_range: an integer equal to the number of dollar signs ("$$$" -> 3). Use null if not stated.
- signatures: a list of the signature or "hero" dishes, as short strings. Use [] if none.
- vibe: a short phrase capturing the atmosphere. Use null if not stated.
- shortcomings: a list of weaknesses or complaints mentioned. Use [] if none.
- Do not invent facts that are not in the description."""


def build_extraction_prompt(restaurant_paragraph: str) -> Tuple[str, str]:
    """Return (system_message, user_prompt) for one-shot extraction."""
    user_prompt = f"""Task: Extract the restaurant attributes from the description below into the JSON format shown in the example.

Restaurant description:
{restaurant_paragraph}

Example:
Input restaurant description: {EXAMPLE_PARAGRAPH}
Output:
{EXAMPLE_OUTPUT}

Output:"""
    return _EXTRACTION_SYSTEM, user_prompt


_REPAIR_SYSTEM = """You are a JSON repair specialist.
You receive a candidate JSON object that failed schema validation, plus the validation error.
Return a corrected JSON object that fixes only the reported problems and keeps all other values.

Rules:
- Output ONLY the corrected JSON object. No prose, no Markdown code fences."""


def build_repair_prompt(candidate_json_output: str, error_message: str) -> Tuple[str, str]:
    """Return (system_message, user_prompt) asking the model to repair a bad output."""
    user_prompt = f"""The following JSON output is invalid.

Invalid output:
{candidate_json_output}

Validation error:
{error_message}

Return the corrected JSON object only."""
    return _REPAIR_SYSTEM, user_prompt
