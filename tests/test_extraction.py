import json

import pytest

from culinary_kb.ingestion.extraction import ExtractionError, extract_restaurant

VALID = {
    "name": "Mar de Cortez",
    "location": "Santa Monica",
    "type": "casual taqueria",
    "food_style": "Baja-style seafood",
    "rating": 4.2,
    "price_range": 1,
    "signatures": ["beer-battered snapper tacos"],
    "vibe": "salt-air energy",
    "environment": "open-air dining near the pier.",
    "shortcomings": [],
}


class ScriptedLLM:
    """Returns pre-canned responses in order and records the prompts it was given."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat(self, system_msg, user_msg):
        self.calls.append((system_msg, user_msg))
        return self._responses.pop(0)


def test_valid_first_response_needs_no_repair():
    llm = ScriptedLLM([json.dumps(VALID)])
    restaurant = extract_restaurant("some text", llm, max_repair_attempts=2)
    assert restaurant.name == "Mar de Cortez"
    assert len(llm.calls) == 1


def test_code_fenced_json_is_accepted():
    llm = ScriptedLLM(["```json\n" + json.dumps(VALID) + "\n```"])
    assert extract_restaurant("some text", llm).price_range == 1
    assert len(llm.calls) == 1


def test_invalid_output_is_repaired_with_error_message():
    bad = dict(VALID, price_range=7)  # violates ge=1, le=4
    llm = ScriptedLLM([json.dumps(bad), json.dumps(VALID)])

    restaurant = extract_restaurant("some text", llm, max_repair_attempts=2)

    assert restaurant.price_range == 1
    assert len(llm.calls) == 2
    repair_user_prompt = llm.calls[1][1]
    assert "price_range" in repair_user_prompt  # the validation error was fed back


def test_gives_up_after_max_repair_attempts():
    llm = ScriptedLLM(["not json"] * 3)
    with pytest.raises(ExtractionError):
        extract_restaurant("some text", llm, max_repair_attempts=2)
    assert len(llm.calls) == 3  # initial + 2 repairs
