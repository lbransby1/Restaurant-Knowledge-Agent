"""Tests for recipe search, conversation history, and the recipe and history wiring. Models and embedders are fake."""

import json

import numpy as np

from culinary_kb.agents import AGENTS, TASKS_BY_KEY
from culinary_kb.agents.prompts import agent_system_prompt
from culinary_kb.agents.workflow import NO_RECIPE_SEARCH, NO_RECIPES_NEEDED, run_recommendation_workflow
from culinary_kb.chat.bot import answer_message, format_history, handle_message, last_assistant_reply, make_recommender, normalize_history
from culinary_kb.chat.intent import classify_intent
from culinary_kb.chat.recipes import NO_RECIPE_MATCH, RecipeIndex, format_recipe, make_recipe_search

RECIPES = [
    {
        "id": 1,
        "name": "Classic Margherita Pizza",
        "cuisine": "Italian",
        "servings": 2,
        "prep_time": "20 mins",
        "cook_time": "15 mins",
        "ingredients": ["1 pizza dough ball", "1 cup mozzarella", "6 basil leaves"],
        "directions": ["Preheat oven to 250C.", "Roll out the dough.", "Bake until crisp."],
    },
    {
        "id": 2,
        "name": "Thai Green Curry",
        "cuisine": "Thai",
        "servings": 4,
        "ingredients": ["2 tbsp green curry paste", "400 ml coconut milk", "chicken thighs"],
        "directions": ["Fry the paste.", "Add coconut milk and chicken.", "Simmer 15 minutes."],
    },
]


def keyword_embed(texts):
    """A fake embedder: each known word gets its own axis, so the nearest recipe shares the most words."""
    vocabulary = ["pizza", "mozzarella", "basil", "thai", "curry", "coconut", "chicken", "dough", "paste"]
    rows = []
    for text in texts:
        lowered = text.lower()
        vector = np.array([1.0 if word in lowered else 0.0 for word in vocabulary], dtype=np.float32)
        norm = np.linalg.norm(vector)
        rows.append(vector / norm if norm else vector)
    return np.array(rows, dtype=np.float32)


class ScriptedLLM:
    """Answers by system prompt, and records every call so tests can read the user messages."""

    def __init__(self, intent="recipe", default="ok"):
        self.intent = intent
        self.default = default
        self.calls = []

    def chat(self, system_msg, user_msg):
        self.calls.append((system_msg, user_msg))
        if "intent classifier" in system_msg:
            return self.intent
        if "preference extractor" in system_msg:
            return '{"favorite_cuisines": []}'
        if "strict QA judge" in system_msg:  # pragma: no cover
            return "{}"
        return self.default

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("not used")

    def messages_for(self, key):
        system = agent_system_prompt(AGENTS[TASKS_BY_KEY[key].agent])
        return [user for sys_msg, user in self.calls if sys_msg == system]


# --- recipe search ---

def test_a_recipe_is_formatted_with_every_ingredient_and_step_in_order():
    text = format_recipe(RECIPES[0])
    assert "### Classic Margherita Pizza (Italian)" in text
    assert "- 1 cup mozzarella" in text
    assert "1. Preheat oven to 250C." in text
    assert "3. Bake until crisp." in text
    assert "Prep: 20 mins" in text


def test_recipe_search_returns_the_closest_recipe_with_its_method():
    index = RecipeIndex(RECIPES, keyword_embed)
    hits = index.search("a thai curry with coconut milk", k=1)
    assert hits[0]["name"] == "Thai Green Curry"


def test_make_recipe_search_returns_full_text_for_the_match(tmp_path):
    path = tmp_path / "recipes.json"
    path.write_text(json.dumps(RECIPES), encoding="utf-8")
    search = make_recipe_search(path, k=1, embed=keyword_embed)
    text = search("classic pizza with mozzarella")
    assert "Classic Margherita Pizza" in text
    assert "1. Preheat oven to 250C." in text


def test_an_empty_collection_says_nothing_matched(tmp_path):
    path = tmp_path / "recipes.json"
    path.write_text("[]", encoding="utf-8")
    assert make_recipe_search(path, embed=keyword_embed)("anything") == NO_RECIPE_MATCH


# --- conversation history ---

def test_history_accepts_gradio_pairs_and_message_dicts():
    pairs = [["Hi there", "Hello! What are you craving?"]]
    dicts = [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello! What are you craving?"}]
    assert normalize_history(pairs) == normalize_history(dicts)
    assert normalize_history(None) == []


def test_history_keeps_only_recent_turns_and_shortens_long_messages():
    turns = []
    for n in range(6):
        turns.append([f"question {n}", f"answer {n}"])
    turns[-1][1] = "x" * 2000
    text = format_history(turns, turns=2, chars=50)
    assert "question 0" not in text
    assert "question 4" in text and "question 5" in text
    assert "..." in text
    assert len(max(text.splitlines(), key=len)) < 80


def test_last_assistant_reply_finds_the_latest_assistant_line():
    history = "User: pizza?\nAssistant: Try the margherita.\nUser: and?\nAssistant: Or the curry."
    assert last_assistant_reply(history) == "Or the curry."
    assert last_assistant_reply("") == ""


def test_intent_sees_the_earlier_conversation_for_a_follow_up():
    llm = ScriptedLLM(intent="recipe")
    classify_intent("How do I make the first one?", llm, history="User: pizza?\nAssistant: Try the margherita.")
    _, user_message = llm.calls[-1]
    assert "Conversation so far" in user_message
    assert "Latest message: How do I make the first one?" in user_message


def test_the_report_and_profile_see_the_earlier_conversation():
    llm = ScriptedLLM(intent="both")
    seen = {}

    def recommend(message, preferences, intent, history=""):
        seen["history"] = history
        return "ok"

    answer_message("And a dessert?", llm, recommend, history=[["Thai food?", "Try green curry."]])
    assert "Try green curry." in seen["history"]


# --- recipes in the chat answer ---

def test_a_recipe_request_puts_the_full_recipe_into_the_report():
    llm = ScriptedLLM(intent="recipe")
    recommend = make_recommender(llm, None, make_recipe_search_fake())
    recommend("How do I make a classic pizza?", {"favorite_cuisines": []}, "recipe", "")
    report_input = llm.messages_for("generate_recommendations")[0]
    assert "## Full recipes from the recipe collection" in report_input
    assert "1. Preheat oven to 250C." in report_input


def make_recipe_search_fake():
    return lambda query: f"### Classic Margherita Pizza (Italian)\nMethod:\n1. Preheat oven to 250C.\n(query: {query[:30]})"


def test_a_restaurant_request_does_not_search_recipes():
    llm = ScriptedLLM(intent="restaurant")

    def must_not_search(query):
        raise AssertionError("restaurant requests should not search recipes")

    recommend = make_recommender(llm, None, must_not_search)
    recommend("Where should I eat?", {"favorite_cuisines": []}, "restaurant", "")
    report_input = llm.messages_for("generate_recommendations")[0]
    assert NO_RECIPES_NEEDED in report_input


def test_without_a_recipe_collection_the_report_says_so():
    llm = ScriptedLLM(intent="both")
    recommend = make_recommender(llm, None, None)
    recommend("Dinner ideas?", {"favorite_cuisines": []}, "both", "")
    assert NO_RECIPE_SEARCH in llm.messages_for("generate_recommendations")[0]


def test_a_follow_up_searches_recipes_on_the_last_assistant_reply_too():
    llm = ScriptedLLM(intent="recipe")
    queries = []
    recommend = make_recommender(llm, None, lambda query: queries.append(query) or "recipe text")
    history = "User: pizza?\nAssistant: Try the Classic Margherita Pizza."
    recommend("How do I make the first one?", {"favorite_cuisines": []}, "recipe", history)
    assert "Classic Margherita Pizza" in queries[0]
    assert "How do I make the first one?" in queries[0]


def test_the_report_is_asked_for_a_conversational_answer():
    report = TASKS_BY_KEY["generate_recommendations"]
    assert "warm" in report.description
    assert "numbered" in report.description
    assert "conversational" in report.expected_output
    assert "Name a restaurant only if it appears in the retrieved restaurants list" in report.description
    assert "from your own knowledge" in report.description


def test_handle_message_still_works_without_history():
    llm = ScriptedLLM(intent="clarification")
    assert "food recommendation assistant" in handle_message("hi", llm, lambda *a: "unused")


def test_workflow_passes_recipes_through_to_the_report_only():
    class Fake:
        def __init__(self):
            self.calls = []

        def chat(self, system_msg, user_msg):
            self.calls.append(user_msg)
            return "out"

        def chat_with_image(self, *a):  # pragma: no cover
            raise AssertionError

    llm = Fake()
    result = run_recommendation_workflow(llm, "data", route="recipe", recipes=lambda profile: "FULL RECIPE TEXT")
    assert "FULL RECIPE TEXT" in llm.calls[-1]
    assert set(result.outputs) == {"generate_profile", "generate_recommendations", "check_fit"}
