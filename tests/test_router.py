"""Tests for the router (which agents each route runs) and the parallel workflow. The model is fake, so these run offline."""

import threading
import time

import pytest

from culinary_kb.agents import TASKS, route_for_intent, run_recommendation_workflow, tasks_for
from culinary_kb.agents.prompts import agent_system_prompt
from culinary_kb.agents.router import SCOPE_BY_ROUTE
from culinary_kb.agents.specs import AGENTS, TASKS_BY_KEY
from culinary_kb.agents.workflow import NO_RETRIEVAL

PROFILE = "generate_profile"
RETRIEVE = "retrieve_candidates"
STYLES = "analyze_food_styles"
TRENDS = "analyze_trends"
NUTRITION = "evaluate_nutrition"
REPORT = "generate_recommendations"
CHECK = "check_fit"
RESTRICTED = {"dietary_restrictions": ["vegan"]}


class TaskModel:
    """Answers each agent by its system prompt. Records every call, and can make some tasks slow."""

    def __init__(self, delay_for=None, delay=0.0):
        self.delay_for = delay_for or {}
        self.delay = delay
        self.calls = []
        self.user_messages = {}
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def chat(self, system_msg, user_msg):
        key = next(t.key for t in TASKS if agent_system_prompt(AGENTS[t.agent]) == system_msg)
        with self._lock:
            self.calls.append(key)
            self.user_messages[key] = user_msg
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if key in self.delay_for:
                time.sleep(self.delay_for[key])
            return f"{key} output"
        finally:
            with self._lock:
                self.active -= 1

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("not used")


def run(route, preferences=None, model=None, retrieve=lambda profile: "- Sakura Garden", workers=4):
    model = model or TaskModel()
    result = run_recommendation_workflow(model, "user data", retrieve=retrieve, route=route, preferences=preferences, workers=workers)
    return model, result


# --- the router ---

def test_a_recipe_request_runs_only_the_profile_and_the_report():
    assert tasks_for("recipe") == (PROFILE, REPORT, CHECK)


def test_a_recipe_request_never_needs_nutrition_even_with_restrictions():
    assert NUTRITION not in tasks_for("recipe", RESTRICTED)


def test_a_restaurant_request_runs_retrieval_and_food_style_only():
    assert tasks_for("restaurant") == (PROFILE, RETRIEVE, STYLES, REPORT, CHECK)


def test_a_both_request_adds_the_trend_analysis():
    assert tasks_for("both") == (PROFILE, RETRIEVE, STYLES, TRENDS, REPORT, CHECK)


def test_nutrition_is_added_only_when_the_user_has_dietary_restrictions():
    assert NUTRITION not in tasks_for("restaurant", {"dietary_restrictions": []})
    assert NUTRITION in tasks_for("restaurant", RESTRICTED)
    assert NUTRITION in tasks_for("both", RESTRICTED)


def test_the_intent_maps_to_its_route_and_anything_else_is_treated_as_both():
    assert route_for_intent("recipe") == "recipe"
    assert route_for_intent("restaurant") == "restaurant"
    assert route_for_intent("both") == "both"
    assert route_for_intent("clarification") == "both"


def test_an_unknown_route_is_an_error_not_a_silent_full_run():
    with pytest.raises(ValueError):
        tasks_for("everything")


def test_every_route_has_a_scope():
    assert set(SCOPE_BY_ROUTE) == {"restaurant", "recipe", "both"}


# --- the workflow runs the planned tasks ---

@pytest.mark.parametrize("route", ["recipe", "restaurant", "both"])
def test_the_workflow_runs_exactly_the_tasks_the_route_plans(route):
    for prefs in (None, RESTRICTED):
        model, result = run(route, prefs)
        assert set(model.calls) == set(tasks_for(route, prefs))
        assert result.recommendations == f"{REPORT} output"


def test_a_recipe_request_does_not_retrieve_from_the_index():
    def must_not_retrieve(profile):
        raise AssertionError("recipe requests should not query the index")

    model, result = run("recipe", None, retrieve=must_not_retrieve)
    assert RETRIEVE not in model.calls


def test_the_report_is_scoped_to_the_route():
    model, _ = run("recipe")
    assert SCOPE_BY_ROUTE["recipe"] in model.user_messages[REPORT]
    model, _ = run("restaurant")
    assert SCOPE_BY_ROUTE["restaurant"] in model.user_messages[REPORT]


def test_the_report_only_reads_the_outputs_its_route_produced():
    model, _ = run("restaurant")
    report_message = model.user_messages[REPORT]
    assert "## Food style analysis" in report_message
    assert "## Food trend analysis" not in report_message
    assert "## Nutrition evaluation" not in report_message


def test_without_a_route_all_seven_tasks_run_as_before():
    model = TaskModel()
    result = run_recommendation_workflow(model, "user data", retrieve=lambda p: "x")
    assert set(model.calls) == set(TASKS_BY_KEY)
    assert len(model.calls) == 7


def test_without_retrieval_the_retriever_task_says_so():
    model, _ = run("restaurant", None, retrieve=None)
    assert NO_RETRIEVAL in model.user_messages[RETRIEVE]


# --- parallel execution ---

def test_independent_analyses_run_at_the_same_time():
    model = TaskModel(delay_for={TRENDS: 0.3, STYLES: 0.3, NUTRITION: 0.3}, delay=0.3)
    started = time.perf_counter()
    run("both", RESTRICTED, model=model, workers=4)
    elapsed = time.perf_counter() - started
    assert model.max_active >= 2
    # Three 0.3 s analyses take about 0.3 s together, not 0.9 s one after another.
    assert elapsed < 0.3 * 3 + 0.5


def test_one_worker_runs_the_tasks_one_at_a_time():
    model = TaskModel(delay_for={TRENDS: 0.05, STYLES: 0.05, NUTRITION: 0.05})
    run("both", RESTRICTED, model=model, workers=1)
    assert model.max_active == 1


def test_a_task_waits_for_the_tasks_it_reads():
    model, _ = run("both", RESTRICTED, workers=4)
    assert model.calls[0] == PROFILE
    assert model.calls.index(RETRIEVE) > model.calls.index(PROFILE)
    assert model.calls[-1] == CHECK
    assert model.calls.index(REPORT) > model.calls.index(TRENDS)
    for analysis in (STYLES, TRENDS, NUTRITION):
        assert model.calls.index(analysis) > model.calls.index(RETRIEVE)
        assert model.calls.index(analysis) < model.calls.index(REPORT)


def test_the_report_waits_for_every_planned_analysis():
    model = TaskModel(delay_for={TRENDS: 0.2})
    _, result = run("both", None, model=model, workers=4)
    assert set(result.outputs) == set(tasks_for("both"))
    assert result.outputs[REPORT] == f"{REPORT} output"
