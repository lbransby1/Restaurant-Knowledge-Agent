import pytest

from culinary_kb.agents import AGENTS, TASKS, TASKS_BY_KEY, agent_system_prompt, run_recommendation_workflow, run_task, task_user_message
from culinary_kb.agents.workflow import NO_RETRIEVAL

SAMPLE_USER_DATA = "Visited Green Earth Cafe (Vegan, $) 3 times. 'Trying to eat more plant-based meals.'"


class FakeChatLLM:
    """Records every call and returns a reply that names the task it answered."""

    def __init__(self):
        self.calls = []

    def chat(self, system_msg, user_msg):
        self.calls.append((system_msg, user_msg))
        return f"reply {len(self.calls)}"

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover - not used here
        raise AssertionError("agents only use text")


def test_six_agents_and_seven_tasks_are_defined():
    assert len(AGENTS) == 7
    assert len(TASKS) == 7
    assert len(TASKS_BY_KEY) == 7


def test_every_task_names_a_known_agent_and_reads_earlier_results_only():
    seen = {"user_data", "candidates"}
    for task in TASKS:
        assert task.agent in AGENTS, task.key
        assert set(task.inputs) <= seen, f"{task.key} reads a result that has not been produced yet"
        seen.add(task.key)


def test_food_style_goal_is_filled_in():
    goal = AGENTS["food_style"].goal
    assert goal.strip()
    assert "cuisine" in goal.lower() and "flavor" in goal.lower()


def test_agent_prompt_contains_role_goal_and_backstory():
    agent = AGENTS["food_style"]
    prompt = agent_system_prompt(agent)
    assert f"You are a {agent.role}." in prompt
    assert agent.goal in prompt
    assert agent.backstory in prompt


def test_task_message_includes_only_the_inputs_it_declares():
    task = TASKS_BY_KEY["generate_profile"]
    message = task_user_message(task, {"user_data": SAMPLE_USER_DATA, "candidates": "should not appear"})
    assert SAMPLE_USER_DATA in message
    assert task.expected_output in message
    assert "should not appear" not in message


def test_run_task_refuses_to_run_without_its_inputs():
    with pytest.raises(KeyError, match="generate_profile"):
        run_task(FakeChatLLM(), TASKS_BY_KEY["analyze_trends"], {"user_data": SAMPLE_USER_DATA})


def test_workflow_runs_tasks_in_order_and_returns_the_report():
    llm = FakeChatLLM()
    result = run_recommendation_workflow(llm, SAMPLE_USER_DATA, retrieve=lambda profile: "CANDIDATE LIST")

    assert list(result.outputs) == [task.key for task in TASKS]
    assert len(llm.calls) == 7
    assert result.recommendations == "reply 6"


def test_retrieved_candidates_reach_the_retriever_and_later_tasks():
    llm = FakeChatLLM()
    seen_profiles = []

    def retrieve(profile):
        seen_profiles.append(profile)
        return "CANDIDATE LIST"

    run_recommendation_workflow(llm, SAMPLE_USER_DATA, retrieve=retrieve)

    # The retriever is called once, with the profile from the first task.
    assert seen_profiles == ["reply 1"]
    retriever_message = llm.calls[1][1]
    assert "CANDIDATE LIST" in retriever_message
    assert "reply 1" in retriever_message
    # The report (the last task before the fit check) sees every earlier output.
    final_message = llm.calls[-2][1]
    for expected in ("reply 1", "reply 2", "reply 3", "reply 4", "reply 5"):
        assert expected in final_message


def test_workflow_without_retrieval_says_so():
    llm = FakeChatLLM()
    run_recommendation_workflow(llm, SAMPLE_USER_DATA)
    assert NO_RETRIEVAL in llm.calls[1][1]


def test_each_call_uses_its_agents_system_prompt():
    llm = FakeChatLLM()
    run_recommendation_workflow(llm, SAMPLE_USER_DATA)
    for task, (system_msg, _) in zip(TASKS, llm.calls):
        assert AGENTS[task.agent].role in system_msg, task.key
