"""Tests for the eval harness itself. The bot and the judge are fake, so these run offline."""

import json

from culinary_kb.agents import TASKS_BY_KEY, TASKS
from culinary_kb.agents.prompts import agent_system_prompt
from culinary_kb.agents.specs import AGENTS
from culinary_kb.chat import make_recommender
from culinary_kb.chat.intent import INTENTS
from culinary_kb.evals import (
    SCENARIOS,
    SCOPE_BY_INTENT,
    named_restaurants,
    parse_verdict,
    run_scenarios,
    summarize,
)
from culinary_kb.evals.judge import judge_prompt
from culinary_kb.evals.runner import ScenarioResult, fixed_bot, format_latency, format_table, latency_summary, write_report
from culinary_kb.evals.scenarios import Scenario
from culinary_kb.evals.timing import TimedLLM, Timeline, label_for, latency_stats, percentile, timed_search

NAMES = ["The Gilded Artichoke", "Sakura Garden", "Mar de Cortez", "Cafe"]
GOOD_VERDICT = json.dumps({"scope_ok": True, "rubric_ok": True, "grounded_ok": True, "explanation": "OK"})


class FakeModel:
    """Answers by the system prompt: intent classifier, preference extractor, judge, or (anything else) a task."""

    def __init__(self, intent="recipe", verdict=GOOD_VERDICT, preferences='{"favorite_cuisines": []}', task_reply="task output"):
        self.intent = intent
        self.verdict = verdict
        self.preferences = preferences
        self.task_reply = task_reply

    def chat(self, system_msg, user_msg):
        if "intent classifier" in system_msg:
            return self.intent
        if "preference extractor" in system_msg:
            return self.preferences
        if "strict QA judge" in system_msg:
            return self.verdict
        return self.task_reply

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("not used")


def scenario(**overrides):
    values = dict(
        id="s1",
        message="How do I make soup?",
        expected_intent="recipe",
        rubric=("Gives a soup recipe.",),
        category="recipe only",
    )
    values.update(overrides)
    return Scenario(**values)


def recommend_returning(text):
    return lambda message, preferences, intent, history="": text


def result_with(total, error="", **timing):
    stages = {"total": total, "retrieval": 0.1, "intent": 0.2, "preferences": 0.3, "tasks": {}}
    stages.update(timing)
    return ScenarioResult(
        id="x", category="", message="", expected_intent="recipe", actual_intent="recipe", reply="",
        routing_ok=True, named_restaurants=[], names_ok=True, verdict=None, seconds=total, error=error, timings=stages,
    )


# --- the scenario set ---

def test_scenario_ids_are_unique_and_every_scenario_is_checkable():
    ids = [s.id for s in SCENARIOS]
    assert len(ids) == len(set(ids))
    for s in SCENARIOS:
        assert s.expected_intent in INTENTS
        assert s.rubric, f"{s.id} has no rubric"


def test_every_intent_has_at_least_one_scenario_and_a_scope():
    assert {s.expected_intent for s in SCENARIOS} == set(INTENTS)
    assert set(SCOPE_BY_INTENT) == set(INTENTS)


def test_the_recipe_only_and_feel_like_examples_are_in_the_bench():
    by_intent = {}
    for s in SCENARIOS:
        by_intent.setdefault(s.expected_intent, []).append(s.message)
    assert any("recipe" in m.lower() for m in by_intent["recipe"])
    assert any("feel like" in m.lower() for m in by_intent["both"])


# --- the judge's reply ---

def test_parse_verdict_reads_a_fenced_reply():
    verdict = parse_verdict("```json\n" + GOOD_VERDICT + "\n```")
    assert verdict.passed
    assert verdict.error == ""


def test_parse_verdict_turns_a_non_json_reply_into_an_error_not_a_pass():
    verdict = parse_verdict("I think it is fine.")
    assert not verdict.passed
    assert verdict.error


def test_parse_verdict_rejects_a_missing_flag():
    verdict = parse_verdict(json.dumps({"scope_ok": True, "rubric_ok": True}))
    assert not verdict.passed
    assert "grounded_ok" in verdict.error


def test_parse_verdict_fails_when_any_check_fails():
    verdict = parse_verdict(json.dumps({"scope_ok": True, "rubric_ok": False, "grounded_ok": True, "explanation": "missed"}))
    assert not verdict.passed
    assert verdict.explanation == "missed"


def test_judge_prompt_carries_scope_rubric_names_and_reply_in_delimiters():
    prompt = judge_prompt(scenario(), "Try this soup.", NAMES)
    assert SCOPE_BY_INTENT["recipe"] in prompt
    assert "- Gives a soup recipe." in prompt
    assert "- Sakura Garden" in prompt
    assert "<reply>\nTry this soup.\n</reply>" in prompt


# --- deterministic checks ---

def test_named_restaurants_is_case_insensitive_and_skips_short_names():
    reply = "Try the gilded artichoke, or Mar de Cortez. Cafe is nearby."
    assert named_restaurants(reply, NAMES) == ["The Gilded Artichoke", "Mar de Cortez"]


# --- running scenarios ---

def test_a_correct_reply_passes():
    results = run_scenarios([scenario()], fixed_bot(FakeModel("recipe"), recommend_returning("Soup: ...")), FakeModel(), NAMES)
    assert results[0].status == "pass"
    assert results[0].failures() == []


def test_the_wrong_route_fails_even_when_the_judge_passes():
    results = run_scenarios(
        [scenario(expected_intent="recipe")], fixed_bot(FakeModel("restaurant"), recommend_returning("Sakura Garden")), FakeModel(), NAMES
    )
    result = results[0]
    assert not result.routing_ok
    assert result.status == "fail"
    assert any("routed as 'restaurant'" in reason for reason in result.failures())


def test_a_recipe_only_reply_that_names_a_restaurant_fails_the_name_check():
    results = run_scenarios(
        [scenario(expected_intent="recipe")],
        fixed_bot(FakeModel("recipe"), recommend_returning("Make soup, then eat at Sakura Garden.")),
        FakeModel(),
        NAMES,
    )
    assert results[0].named_restaurants == ["Sakura Garden"]
    assert not results[0].names_ok
    assert results[0].status == "fail"


def test_a_both_reply_may_name_restaurants():
    results = run_scenarios(
        [scenario(expected_intent="both", rubric=("Gives both.",))],
        fixed_bot(FakeModel("both"), recommend_returning("Sakura Garden, and a Thai soup recipe.")),
        FakeModel(),
        NAMES,
    )
    assert results[0].names_ok
    assert results[0].status == "pass"


def test_a_judge_that_cannot_be_read_is_an_error_not_a_pass():
    results = run_scenarios([scenario()], fixed_bot(FakeModel("recipe"), recommend_returning("Soup")), FakeModel(verdict="not json"), NAMES)
    assert results[0].status == "error"
    assert summarize(results)["error"] == 1


def test_a_bot_exception_is_reported_as_an_error():
    class Broken(FakeModel):
        def chat(self, system_msg, user_msg):
            raise RuntimeError("no network")

    results = run_scenarios([scenario()], fixed_bot(Broken(), recommend_returning("unused")), FakeModel(), NAMES)
    assert results[0].status == "error"
    assert "no network" in results[0].error


def test_scoring_failures_are_each_reported_with_their_reason():
    bad = json.dumps({"scope_ok": False, "rubric_ok": True, "grounded_ok": False, "explanation": "gave restaurants"})
    results = run_scenarios([scenario()], fixed_bot(FakeModel("recipe"), recommend_returning("Sakura Garden")), FakeModel(verdict=bad), NAMES)
    reasons = " | ".join(results[0].failures())
    assert "scope" in reasons
    assert "grounding" in reasons
    assert "gave restaurants" in reasons


def test_parallel_run_keeps_the_scenario_order():
    scenarios = [scenario(id=f"s{i}") for i in range(6)]
    results = run_scenarios(scenarios, fixed_bot(FakeModel("recipe"), recommend_returning("Soup")), FakeModel(), NAMES, workers=3)
    assert [r.id for r in results] == [f"s{i}" for i in range(6)]


# --- timing ---

def test_label_for_names_each_step_from_its_system_prompt():
    assert label_for("You are an intent classifier for a food recommendation system.") == "intent"
    assert label_for("You are a preference extractor for a food recommendation system.") == "preferences"
    assert label_for(agent_system_prompt(AGENTS["nutrition"])) == "task:evaluate_nutrition"
    assert label_for("something else") == "other"


def test_a_full_request_is_timed_stage_by_stage_and_excludes_the_judge():
    model = FakeModel("both", preferences='{"favorite_cuisines": ["Thai"], "dietary_restrictions": ["vegetarian"]}')
    search = lambda message, preferences: "- Sakura Garden | cuisine: Thai"  # noqa: E731

    def bot(timeline):
        llm = TimedLLM(model, timeline)
        return llm, make_recommender(llm, timed_search(search, timeline))

    results = run_scenarios([scenario(expected_intent="both", rubric=("Gives both.",))], bot, FakeModel(), NAMES)
    timings = results[0].timings

    assert timings["model_calls"] == 2 + len(TASKS)  # intent, preferences, and the six tasks
    assert set(timings["tasks"]) == set(TASKS_BY_KEY)
    assert {"total", "retrieval", "intent", "preferences", "judge_seconds"} <= set(timings)
    assert timings["total"] >= timings["model_seconds"] - 0.01  # the total covers the model calls
    assert results[0].seconds == timings["total"]


def test_retrieval_time_is_recorded_on_its_own():
    timeline = Timeline()

    def slow_search(message, preferences):
        import time

        time.sleep(0.02)
        return "none"

    timed = timed_search(slow_search, timeline)
    timed("query", {})
    assert timeline.retrieval_seconds >= 0.02


def test_summary_puts_task_times_in_their_own_map():
    timeline = Timeline(calls=[("intent", 0.5), ("task:generate_profile", 1.0), ("task:analyze_trends", 2.0)])
    summary = timeline.summary(4.0)
    assert summary["intent"] == 0.5
    assert summary["tasks"] == {"generate_profile": 1.0, "analyze_trends": 2.0}
    assert summary["model_calls"] == 3


def test_percentile_and_median_use_the_nearest_rank():
    values = list(range(1, 11))  # 1..10
    assert percentile(values, 0.9) == 9
    assert percentile(values, 0.5) == 5
    assert latency_stats([1, 2, 3, 4])["median"] == 2.5
    assert latency_stats([1, 2, 3, 4])["max"] == 4


def test_latency_summary_skips_errors_and_reports_each_stage():
    results = [result_with(1.0), result_with(3.0), result_with(9.0, error="boom")]
    stats = latency_summary(results)
    assert stats["total"]["n"] == 2
    assert stats["total"]["median"] == 2.0
    assert stats["retrieval"]["n"] == 2


def test_latency_table_lists_every_stage():
    results = [result_with(2.0, tasks={"generate_profile": 0.8})]
    table = format_latency(results)
    assert "total" in table
    assert "retrieval" in table
    assert "task:generate_profile" in table


def test_format_table_shows_bot_seconds_and_totals():
    results = run_scenarios([scenario()], fixed_bot(FakeModel("restaurant"), recommend_returning("Sakura Garden")), FakeModel(), NAMES)
    table = format_table(results)
    assert "BOT s" in table
    assert "FAIL" in table
    assert "0 passed, 1 failed, 0 errors, of 1 scenarios" in table


# --- report ---

def test_write_report_saves_replies_timings_and_latency(tmp_path):
    results = run_scenarios([scenario()], fixed_bot(FakeModel("recipe"), recommend_returning("Soup")), FakeModel(), NAMES)
    path = write_report(results, tmp_path, {"bot_model": "x"})
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["summary"] == {"total": 1, "pass": 1, "fail": 0, "error": 0, "routing_failures": 0}
    assert saved["results"][0]["reply"] == "Soup"
    assert saved["results"][0]["status"] == "pass"
    assert "total" in saved["results"][0]["timings"]
    assert "total" in saved["latency"]
    assert saved["settings"] == {"bot_model": "x"}


# --- tokens ---

class UsageModel(FakeModel):
    """A fake client that reports tokens, as the Claude client does: 100 in and 10 out for each call."""

    def chat_usage(self, system_msg, user_msg):
        from culinary_kb.llm import Usage

        return self.chat(system_msg, user_msg), Usage(100, 10)


def test_timed_llm_records_tokens_when_the_client_reports_them():
    timeline = Timeline()
    TimedLLM(UsageModel("recipe"), timeline).chat(agent_system_prompt(AGENTS["nutrition"]), "x")
    assert timeline.tokens == [("task:evaluate_nutrition", 100, 10)]


def test_clients_without_usage_still_work_and_count_zero_tokens():
    timeline = Timeline()
    assert TimedLLM(FakeModel(), timeline).chat("intent classifier", "hi") == "recipe"
    assert timeline.tokens == []
    assert timeline.summary(1.0)["input_tokens"] == 0


def test_a_full_request_counts_tokens_per_stage_and_excludes_the_judge():
    model = UsageModel("both", preferences='{"favorite_cuisines": ["Thai"], "dietary_restrictions": ["vegetarian"]}')

    def bot(timeline):
        llm = TimedLLM(model, timeline)
        return llm, make_recommender(llm, None)

    judge = UsageModel(verdict=GOOD_VERDICT)
    results = run_scenarios([scenario(expected_intent="both", rubric=("Gives both.",))], bot, judge, NAMES)
    timings = results[0].timings

    calls = 2 + len(TASKS)
    assert timings["input_tokens"] == 100 * calls
    assert timings["output_tokens"] == 10 * calls
    assert timings["stage_tokens"]["intent"] == {"input": 100, "output": 10}
    assert timings["stage_tokens"]["task:generate_profile"] == {"input": 100, "output": 10}
    assert timings["judge_input_tokens"] == 100
    assert timings["judge_output_tokens"] == 10


def test_token_summary_and_table_show_each_stage_and_the_request_total():
    from culinary_kb.evals.runner import format_tokens, token_summary

    results = [result_with(1.0, stage_tokens={"intent": {"input": 50, "output": 2}}, input_tokens=50, output_tokens=2)]
    stats = token_summary(results)
    assert stats["intent"]["input"]["median"] == 50
    assert stats["request"]["output"]["max"] == 2
    table = format_tokens(results)
    assert "intent" in table
    assert "request total" in table
    assert "Tokens per stage (n=1 requests)" in table


def test_a_reply_cut_off_at_the_limit_is_counted_and_shown():
    from culinary_kb.evals.runner import format_tokens, token_summary
    from culinary_kb.llm import Usage

    class CutOff(FakeModel):
        def chat_usage(self, system_msg, user_msg):
            return self.chat(system_msg, user_msg), Usage(100, 4096, truncated=True)

    timeline = Timeline()
    TimedLLM(CutOff("recipe"), timeline).chat(agent_system_prompt(AGENTS["recommendation"]), "x")
    assert timeline.cut_off == ["task:generate_recommendations"]

    results = [result_with(1.0, cut_off=["task:generate_recommendations"], stage_tokens={}, input_tokens=100, output_tokens=4096)]
    assert token_summary(results)["cut_off"] == 1
    assert "Replies cut off at the output limit: 1" in format_tokens(results)
