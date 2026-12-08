"""Tests for the generator + critic design (chat.dialogue), with a fake model."""

import json

from culinary_kb.chat.bot import DATABASE_REPLY
from culinary_kb.chat.dialogue import (
    CRITIC_SYSTEM,
    GENERATOR_SYSTEM,
    Grounding,
    answer_dialogue,
    parse_critique,
    parse_draft,
    search_query,
)
from culinary_kb.evals.timing import label_for


class ScriptedModel:
    """Returns the next scripted reply for the generator or the critic, and records every call."""

    def __init__(self, drafts, critiques):
        self.drafts, self.critiques, self.calls = list(drafts), list(critiques), []

    def chat(self, system_msg, user_msg):
        role = "generator" if system_msg == GENERATOR_SYSTEM else "critic"
        self.calls.append((role, user_msg))
        return (self.drafts if role == "generator" else self.critiques).pop(0)

    def chat_with_image(self, *a):  # pragma: no cover
        raise NotImplementedError


APPROVE = json.dumps({"approve": True, "feedback": ""})
REJECT = json.dumps({"approve": False, "feedback": "Remove the restaurants."})


def roles(model):
    return [role for role, _ in model.calls]


# --- parsing ---

def test_parse_draft_splits_the_kind_from_the_reply():
    assert parse_draft("KIND: recipe\n\nHere you go.") == ("recipe", "Here you go.")


def test_parse_draft_without_a_valid_kind_falls_back_to_clarification():
    assert parse_draft("Just text") == ("clarification", "Just text")
    assert parse_draft("KIND: banana\n\nHi")[0] == "clarification"


def test_parse_critique_reads_approval_and_feedback():
    assert parse_critique(APPROVE) == (True, "")
    assert parse_critique("```json\n" + REJECT + "\n```") == (False, "Remove the restaurants.")


def test_an_unreadable_or_empty_rejection_counts_as_approval():
    assert parse_critique("not json") == (True, "")
    assert parse_critique(json.dumps({"approve": False, "feedback": "  "})) == (True, "")
    assert parse_critique(json.dumps(["x"])) == (True, "")


# --- the flow ---

def test_an_approved_draft_takes_two_model_calls():
    model = ScriptedModel(["KIND: recipe\n\nTry soup."], [APPROVE])
    answer = answer_dialogue("soup please", model)
    assert (answer.intent, answer.reply) == ("recipe", "Try soup.")
    assert roles(model) == ["generator", "critic"]


def test_a_rejected_draft_is_rewritten_once_with_the_feedback_and_the_old_draft():
    model = ScriptedModel(["KIND: both\n\nSoup and Cafe X.", "KIND: recipe\n\nTry soup."], [REJECT])
    answer = answer_dialogue("soup recipe", model)
    assert (answer.intent, answer.reply) == ("recipe", "Try soup.")
    assert roles(model) == ["generator", "critic", "generator"]
    rewrite_prompt = model.calls[2][1]
    assert "Remove the restaurants." in rewrite_prompt and "Soup and Cafe X." in rewrite_prompt


def test_the_critic_is_not_asked_twice_so_a_request_costs_at_most_three_calls():
    model = ScriptedModel(["KIND: both\n\na", "KIND: both\n\nb"], [REJECT])
    answer_dialogue("x", model)
    assert len(model.calls) == 3


def test_a_database_reply_uses_the_fixed_text():
    model = ScriptedModel(["KIND: database\n\nSaved your restaurant!"], [APPROVE])
    answer = answer_dialogue("add a restaurant", model)
    assert (answer.intent, answer.reply) == ("database", DATABASE_REPLY)


def test_both_agents_see_the_retrieved_restaurants_and_recipes_and_the_conversation():
    seen = {}
    grounding = Grounding(
        search=lambda q, prefs: seen.setdefault("q", q) and "- Pasta Place | Italian",
        recipe_search=lambda q: "### Carbonara",
    )
    model = ScriptedModel(["KIND: both\n\nok"], [APPROVE])
    answer_dialogue("Something Italian, I guess.", model, grounding, history=[("Help me decide", "What cuisine?")])
    for _, prompt in model.calls:
        assert "Pasta Place" in prompt and "Carbonara" in prompt
        assert "User: Help me decide" in prompt
    assert "Something Italian" in seen["q"] and "What cuisine?" in seen["q"]


def test_retrieval_runs_once_per_request_even_when_the_draft_is_rewritten():
    calls = []
    grounding = Grounding(search=lambda q, p: calls.append(q) or "", recipe_search=lambda q: "")
    answer_dialogue("x", ScriptedModel(["KIND: both\n\na", "KIND: both\n\nb"], [REJECT]), grounding)
    assert len(calls) == 1


def test_every_draft_and_critique_is_handed_to_on_outputs():
    got = {}
    grounding = Grounding(on_outputs=got.update)
    answer_dialogue("x", ScriptedModel(["KIND: both\n\na", "KIND: both\n\nb"], [REJECT]), grounding)
    assert set(got) == {"draft_1", "critique_1", "draft_2"}


def test_an_error_becomes_a_readable_reply_and_outputs_are_still_reported():
    class Boom:
        def chat(self, *a):
            raise RuntimeError("no key")

    got = {}
    answer = answer_dialogue("x", Boom(), Grounding(on_outputs=got.update))
    assert answer.intent == "error" and "no key" in answer.reply and got == {}


def test_search_query_joins_the_previous_user_message_the_message_and_the_last_reply():
    history = [("Help me decide", "What cuisine?")]
    assert search_query("Italian", history) == "Help me decide Italian What cuisine?"
    assert search_query("Italian", []) == "Italian"


def test_timing_labels_the_two_agents():
    assert label_for(GENERATOR_SYSTEM) == "generator"
    assert label_for(CRITIC_SYSTEM) == "critic"


# --- offer recipes flag ---

def test_the_offer_flag_adds_a_rule_to_both_prompts_and_off_leaves_them_unchanged():
    from culinary_kb.chat.dialogue import prompts_for

    assert prompts_for(False) == (GENERATOR_SYSTEM, CRITIC_SYSTEM)
    generator, critic = prompts_for(True)
    assert generator.startswith(GENERATOR_SYSTEM) and "Offer a recipe before you print it" in generator
    assert critic.startswith(CRITIC_SYSTEM) and "Recipe offers" in critic
    assert label_for(generator) == "generator" and label_for(critic) == "critic"


def test_answer_dialogue_sends_the_offer_prompts_only_when_the_flag_is_on():
    class Recorder:
        def __init__(self):
            self.systems = []

        def chat(self, system_msg, user_msg):
            self.systems.append(system_msg)
            return "KIND: recipe\n\nok" if len(self.systems) == 1 else APPROVE

    on, off = Recorder(), Recorder()
    answer_dialogue("x", on, Grounding(offer_recipes=True))
    answer_dialogue("x", off, Grounding())
    assert all("Offer a recipe" in s or "Recipe offers" in s for s in on.systems)
    assert off.systems == [GENERATOR_SYSTEM, CRITIC_SYSTEM]
