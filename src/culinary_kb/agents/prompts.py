"""Turn agent and task definitions into the system and user messages sent to Claude."""

from __future__ import annotations

from typing import Mapping

from .specs import AgentSpec, TaskSpec

# Heading shown above each piece of input in a task message.
INPUT_TITLES = {
    "user_data": "User data",
    "generate_profile": "User profile",
    "candidates": "Candidates from the vector index",
    "retrieve_candidates": "Retrieved restaurants and recipes",
    "analyze_trends": "Food trend analysis",
    "analyze_food_styles": "Food style analysis",
    "evaluate_nutrition": "Nutrition evaluation",
    "generate_recommendations": "Draft reply to the user",
    "scope": "Scope of this report",
    "recipes": "Full recipes from the recipe collection",
}


def agent_system_prompt(agent: AgentSpec) -> str:
    """The system prompt that gives an agent its role, goal and background."""
    return (
        f"You are a {agent.role}.\n\n"
        f"Your goal: {agent.goal}\n\n"
        f"Your background: {agent.backstory}\n\n"
        "Always respond in a professional, helpful manner that reflects your expertise."
    )


def task_user_message(task: TaskSpec, inputs: Mapping[str, str]) -> str:
    """The user message for one task: the instructions, the expected output, then the inputs it reads."""
    sections = [
        f"## Task\n{task.description}",
        f"## Expected output\n{task.expected_output}",
    ]
    for key in task.inputs:
        title = INPUT_TITLES.get(key, key)
        sections.append(f"## {title}\n{inputs[key]}")
    return "\n\n".join(sections)
