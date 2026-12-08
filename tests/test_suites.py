"""Tests for the two tests: Test 1 (single messages) and Test 2 (conversations), and their scores."""

from culinary_kb.evals import SCENARIOS, run_scenarios
from culinary_kb.evals.runner import ScenarioResult, format_suites, suite_summary
from culinary_kb.evals.scenarios import SUITE_NAMES, suite_of

from test_evals import FakeModel, fixed_bot, recommend_returning, scenario, NAMES  # noqa: E402


def result(suite, passed):
    verdict = None
    if passed:
        from culinary_kb.evals.judge import JudgeVerdict

        verdict = JudgeVerdict(True, True, True, "OK")
    return ScenarioResult(
        id=f"{suite}-{passed}", category="", message="", expected_intent="recipe", actual_intent="recipe", reply="",
        routing_ok=True, named_restaurants=[], names_ok=True, verdict=verdict, seconds=1.0, suite=suite,
    )


def test_a_scenario_with_earlier_messages_is_test_2_and_the_rest_are_test_1_unless_tagged_casual():
    for s in SCENARIOS:
        if "casual" in s.tags:
            assert suite_of(s) == "casual"
        elif "offer" in s.tags:
            assert suite_of(s) == "offer"
        else:
            assert suite_of(s) == ("test2" if s.history else "test1")


def test_test_2_has_the_follow_up_scenarios():
    test2 = [s.id for s in SCENARIOS if suite_of(s) == "test2"]
    assert "followup_make_the_first_one" in test2
    assert "followup_vegan_version" in test2
    assert "followup_thanks_closing" in test2
    assert len(test2) == 5


def test_both_tests_have_scenarios():
    assert {suite_of(s) for s in SCENARIOS} == {"test1", "test2", "casual", "offer"}


def test_the_casual_suite_has_its_own_scenarios_and_leaves_tests_1_and_2_unchanged():
    assert len([s for s in SCENARIOS if suite_of(s) == "casual"]) == 6
    assert len([s for s in SCENARIOS if suite_of(s) == "offer"]) == 5
    assert len([s for s in SCENARIOS if suite_of(s) == "test1"]) == 25


def test_each_run_result_records_its_test():
    results = run_scenarios([scenario(), scenario(id="f", history=(("a", "b"),))], fixed_bot(FakeModel("recipe"), recommend_returning("Soup")), FakeModel(), NAMES, workers=1)
    assert [r.suite for r in results] == ["test1", "test2"]


def test_suite_score_is_the_share_of_passed_scenarios_in_that_test():
    results = [result("test1", True), result("test1", False), result("test1", True), result("test2", False)]
    summary = suite_summary(results)
    assert summary["test1"] == {"name": SUITE_NAMES["test1"], "passed": 2, "total": 3, "percent": 66.7}
    assert summary["test2"]["percent"] == 0.0


def test_a_test_with_no_scenarios_run_is_left_out():
    assert set(suite_summary([result("test1", True)])) == {"test1"}


def test_the_score_lines_name_each_test():
    text = format_suites([result("test1", True), result("test2", False)])
    assert "Test 1: single messages" in text
    assert "Test 2: conversations" in text
