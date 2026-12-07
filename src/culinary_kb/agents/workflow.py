"""Runs the six recommendation tasks in order, each through its agent's system prompt.

The workflow calls Claude through the ``ChatLLM`` interface, so tests can pass a fake model.
Retrieval is passed in as a function: ``retrieve(profile_text) -> candidates_text``. The
caller decides how to query the Chroma index (for example with ``retrieval.Retriever``).
If no function is given, the RAG Retriever task works from the profile alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

from ..llm import ChatLLM
from .prompts import agent_system_prompt, task_user_message
from .specs import AGENTS, TASKS, TaskSpec

NO_RETRIEVAL = (
    "(Retrieval is turned off for this run, so no index was queried. Base your work on the user profile alone, "
    "and don't describe these results as coming from the index.)"
)

Retrieve = Callable[[str], str]


@dataclass
class WorkflowResult:
    """The output of every task, keyed by task key, in the order they ran."""

    outputs: Dict[str, str] = field(default_factory=dict)

    @property
    def recommendations(self) -> str:
        """The final output: the Recommendation Expert's report."""
        return self.outputs["generate_recommendations"]


def run_task(llm: ChatLLM, task: TaskSpec, context: Dict[str, str], light_llm: Optional[ChatLLM] = None) -> str:
    """Run one task. ``context`` holds the input values the task reads (see ``TaskSpec.inputs``).

    Light tasks use ``light_llm`` when one is given. Everything else uses ``llm``.
    """
    agent = AGENTS[task.agent]
    missing = [key for key in task.inputs if key not in context]
    if missing:
        raise KeyError(f"Task '{task.key}' needs {missing} before it can run")
    model = light_llm if (task.tier == "light" and light_llm is not None) else llm
    return model.chat(agent_system_prompt(agent), task_user_message(task, context))


def run_recommendation_workflow(
    llm: ChatLLM,
    user_data: str,
    retrieve: Optional[Retrieve] = None,
    light_llm: Optional[ChatLLM] = None,
) -> WorkflowResult:
    """Run the six tasks in order and return every output.

    1. The User Profile Generator reads ``user_data`` and writes a profile.
    2. ``retrieve`` (if given) gets candidates for that profile. The RAG Retriever then filters them.
    3. The trend, food style and nutrition agents each read the profile and the candidates.
    4. The Recommendation Expert reads all of the above and writes the final report.
    """
    result = WorkflowResult()
    context: Dict[str, str] = {"user_data": user_data}

    for task in TASKS:
        if task.key == "retrieve_candidates":
            # Fetch candidates just before the RAG Retriever runs, using the profile from step 1.
            profile = result.outputs["generate_profile"]
            context["candidates"] = retrieve(profile) if retrieve else NO_RETRIEVAL

        output = run_task(llm, task, context, light_llm=light_llm)
        result.outputs[task.key] = output
        context[task.key] = output

    return result
