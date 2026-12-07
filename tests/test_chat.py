import json

import pytest

from culinary_kb.agents import AGENTS
from culinary_kb.chat import classify_intent, extract_preferences, handle_message, make_recommender
from culinary_kb.chat.bot import CLARIFICATION_REPLY, DATABASE_REPLY
from culinary_kb.chat.database import add_recipe_entry, add_restaurant_entry

RESTAURANT_JSON = {
    "name": "Test Taqueria",
    "location": "Pasadena",
    "type": "Casual",
    "food_style": "Mexican",
    "rating": 4.2,
    "price_range": 2,
    "signatures": ["Street tacos"],
    "vibe": "Lively",
    "environment": "Indoor with a patio",
    "shortcomings": [],
}


class ScriptedLLM:
    """Answers by matching the system prompt. ``replies`` maps a substring of the system prompt to a reply."""

    def __init__(self, replies=None, default=""):
        self.replies = replies or {}
        self.default = default
        self.calls = []

    def chat(self, system_msg, user_msg):
        self.calls.append((system_msg, user_msg))
        for key, reply in self.replies.items():
            if key in system_msg:
                return reply
        return self.default

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("the chat only uses text")


INTENT = "intent classifier"
PREFS = "preference extractor"


def test_classify_intent_accepts_a_valid_label_with_noise():
    llm = ScriptedLLM(default=' "Restaurant". ')
    assert classify_intent("Where should I eat?", llm) == "restaurant"


def test_classify_intent_turns_unknown_replies_into_clarification():
    llm = ScriptedLLM(default="I think it's a restaurant question")
    assert classify_intent("Where should I eat?", llm) == "clarification"


def test_extract_preferences_merges_with_defaults():
    llm = ScriptedLLM(replies={PREFS: '{"dietary_restrictions": ["vegetarian"]}'})
    prefs = extract_preferences("I'm vegetarian", llm)
    assert prefs["dietary_restrictions"] == ["vegetarian"]
    assert prefs["price_range"] == "not specified"


def test_extract_preferences_accepts_a_fenced_reply():
    fenced = "```json\n" + json.dumps({"favorite_cuisines": ["Thai"]}) + "\n```"
    llm = ScriptedLLM(replies={PREFS: fenced})
    assert extract_preferences("I love Thai", llm)["favorite_cuisines"] == ["Thai"]


def test_extract_preferences_falls_back_when_the_reply_is_not_json():
    llm = ScriptedLLM(replies={PREFS: "sorry, no idea"})
    prefs = extract_preferences("hello", llm)
    assert prefs["favorite_cuisines"] == []
    assert prefs["dining_occasion"] == "not specified"


def test_clarification_and_database_do_not_call_the_recommender():
    def recommend(*_):
        raise AssertionError("should not run")

    assert handle_message("What can you do?", ScriptedLLM(default="clarification"), recommend) == CLARIFICATION_REPLY
    assert handle_message("Add a restaurant", ScriptedLLM(default="database"), recommend) == DATABASE_REPLY


def test_recommendation_intent_passes_message_preferences_and_intent_to_the_recommender():
    seen = {}

    def recommend(message, preferences, intent, history=""):
        seen.update(message=message, preferences=preferences, intent=intent)
        return "Here are your picks"

    llm = ScriptedLLM(replies={INTENT: "recipe", PREFS: '{"dietary_restrictions": ["vegan"]}'})
    reply = handle_message("Give me a vegan dinner recipe", llm, recommend)

    assert reply == "Here are your picks"
    assert seen["intent"] == "recipe"
    assert seen["preferences"]["dietary_restrictions"] == ["vegan"]


def test_errors_come_back_as_a_reply_instead_of_raising():
    class Broken:
        def chat(self, system_msg, user_msg):
            raise RuntimeError("no network")

    reply = handle_message("hello", Broken(), lambda *a: "unused")
    assert "no network" in reply


def test_recommender_runs_the_six_agent_workflow_and_returns_the_report():
    llm = ScriptedLLM(default="workflow output")
    recommend = make_recommender(llm)

    report = recommend("Vegan dinner please", {"dietary_restrictions": ["vegan"]}, "both")

    assert report == "workflow output"
    assert len(llm.calls) == 7  # one call per agent task, including the fit check
    user_messages = [user for _, user in llm.calls]
    assert any("Request type: both" in message for message in user_messages)
    assert any("Vegan dinner please" in message for message in user_messages)
    assert AGENTS["fit_reviewer"].role in llm.calls[-1][0]
    assert AGENTS["recommendation"].role in llm.calls[-2][0]


def test_add_restaurant_saves_a_validated_record_and_keeps_a_backup(tmp_path):
    path = tmp_path / "restaurants.json"
    path.write_text(json.dumps([{"item_id": 1000001, "name": "Old Place"}]), encoding="utf-8")
    llm = ScriptedLLM(default=json.dumps(RESTAURANT_JSON))

    status = add_restaurant_entry("Test Taqueria", "Mexican", "$$", "Pasadena", "Great street tacos.", llm=llm, path=path)

    assert "item 1000002" in status
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [r["name"] for r in saved] == ["Old Place", "Test Taqueria"]
    assert saved[-1]["item_id"] == 1000002
    backup = json.loads((tmp_path / "restaurants.json.bak").read_text(encoding="utf-8"))
    assert [r["name"] for r in backup] == ["Old Place"]


def test_add_restaurant_saves_nothing_when_the_fields_are_missing(tmp_path):
    path = tmp_path / "restaurants.json"
    status = add_restaurant_entry("", "Mexican", "$$", "Pasadena", "text", llm=ScriptedLLM(), path=path)
    assert "fill in" in status
    assert not path.exists()


def test_add_restaurant_saves_nothing_when_the_description_does_not_validate(tmp_path):
    path = tmp_path / "restaurants.json"
    llm = ScriptedLLM(default="not json at all")
    status = add_restaurant_entry("Test", "Mexican", "$$", "Pasadena", "text", llm=llm, path=path, max_repair_attempts=0)
    assert "Nothing was saved" in status
    assert not path.exists()


def test_add_recipe_says_it_is_not_supported():
    assert "isn't supported" in add_recipe_entry("Pasta")


def test_build_app_creates_the_four_tabs():
    gr = pytest.importorskip("gradio")
    from culinary_kb.chat.app import build_app

    demo = build_app(ScriptedLLM(), lambda *a: "x", lambda *a: "y", lambda *a: "z")
    assert isinstance(demo, gr.Blocks)
    tab_labels = [block.label for block in demo.blocks.values() if type(block).__name__ == "Tab"]
    assert tab_labels == ["💬 Chat", "➕ Add Restaurant", "➕ Add Recipe", "ℹ️ About"]
