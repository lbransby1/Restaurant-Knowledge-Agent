"""Tests for the fit check: the last agent compares the request with the draft and adds a note when the reply falls short."""

from culinary_kb.agents import AGENTS, TASKS_BY_KEY
from culinary_kb.agents.prompts import agent_system_prompt
from culinary_kb.agents.workflow import fit_note, run_recommendation_workflow

DRAFT = "### Thai Green Curry\nMethod:\n1. Fry the paste.\n2. Simmer 15 minutes."
REVIEWER = agent_system_prompt(AGENTS["fit_reviewer"])


class ReviewerLLM:
    """Gives the draft for the report and ``verdict`` for the fit check. Records every user message."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.user_messages = {"report": [], "review": []}

    def chat(self, system_msg, user_msg):
        if system_msg == REVIEWER:
            self.user_messages["review"].append(user_msg)
            return self.verdict
        if system_msg == agent_system_prompt(AGENTS["recommendation"]):
            self.user_messages["report"].append(user_msg)
            return DRAFT
        return "profile or analysis output"

    def chat_with_image(self, *args):  # pragma: no cover
        raise AssertionError("not used")


def run(verdict, route="recipe", recipes=None):
    llm = ReviewerLLM(verdict)
    result = run_recommendation_workflow(
        llm, "User message: I want a 30 minute Thai dinner", route=route, recipes=recipes or (lambda profile: "RECIPE TEXT")
    )
    return llm, result


def test_an_exact_match_leaves_the_draft_unchanged():
    _, result = run('{"match": "exact", "note": ""}')
    assert result.recommendations == DRAFT


def test_a_partial_match_puts_the_note_above_an_unchanged_draft():
    verdict = (
        '{"match": "partial", "note": "I found only one Thai curry under 30 minutes. The Thai Green Curry takes 45 minutes, '
        'which is longer than the 30 you asked for."}'
    )
    _, result = run(verdict)
    assert result.recommendations.startswith("I found only one Thai curry under 30 minutes.")
    assert result.recommendations.endswith(DRAFT)  # the recipe steps are the draft's own text


def test_a_none_match_with_a_note_is_shown():
    _, result = run('{"match": "none", "note": "Nothing in the collection is Ethiopian. These are the closest matches."}')
    assert result.recommendations.startswith("Nothing in the collection is Ethiopian.")


def test_a_fenced_json_reply_is_read():
    verdict = '```json\n{"match": "partial", "note": "Closest match only."}\n```'
    _, result = run(verdict)
    assert result.recommendations.startswith("Closest match only.")


def test_an_unreadable_reply_never_changes_the_draft():
    _, result = run("I think it's fine overall.")
    assert result.recommendations == DRAFT


def test_a_partial_match_with_an_empty_note_adds_nothing():
    _, result = run('{"match": "partial", "note": ""}')
    assert result.recommendations == DRAFT


def test_fit_note_reads_only_what_it_should():
    assert fit_note("") == ""
    assert fit_note('["not", "an", "object"]') == ""
    assert fit_note('{"match": "partial", "note": 42}') == ""
    assert fit_note('{"match": "partial", "note": "  Short note.  "}') == "Short note."


def test_the_reviewer_reads_the_request_the_draft_and_the_recipes():
    llm, _ = run('{"match": "exact", "note": ""}', recipes=lambda profile: "RECIPE TEXT")
    message = llm.user_messages["review"][0]
    assert "I want a 30 minute Thai dinner" in message
    assert DRAFT in message
    assert "RECIPE TEXT" in message


def test_the_fit_check_runs_last_on_every_route():
    for route in ("recipe", "restaurant", "both"):
        _, result = run('{"match": "exact", "note": ""}', route=route)
        assert list(result.outputs)[-1] == "check_fit"


def test_the_reviewer_asks_for_json_and_reads_the_draft():
    task = TASKS_BY_KEY["check_fit"]
    assert "generate_recommendations" in task.inputs
    assert '"match"' in task.expected_output


def test_every_agent_output_is_passed_to_the_debug_hook():
    from culinary_kb.chat.bot import make_recommender
    from culinary_kb.evals.runner import ScenarioResult, format_steps

    llm = ReviewerLLM('{"match": "exact", "note": ""}')
    captured = {}
    recommend = make_recommender(llm, None, None, on_outputs=captured.update)
    recommend("Dinner ideas?", {"favorite_cuisines": []}, "both", "")
    assert {"generate_profile", "generate_recommendations", "check_fit"} <= set(captured)
    assert captured["check_fit"] == '{"match": "exact", "note": ""}'

    result = ScenarioResult(
        id="x", category="", message="Dinner ideas?", expected_intent="both", actual_intent="both", reply=DRAFT,
        routing_ok=True, named_restaurants=[], names_ok=True, verdict=None, seconds=1.0, outputs=captured,
    )
    text = format_steps([result])
    assert "--- check_fit ---" in text
    assert "--- final reply ---" in text
