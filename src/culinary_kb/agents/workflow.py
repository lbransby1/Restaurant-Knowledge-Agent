"""Runs the recommendation tasks, each through its agent's system prompt, in parallel where the dependencies allow.

The workflow calls Claude through the ``ChatLLM`` interface, so tests can pass a fake model.
Retrieval is passed in as a function: ``retrieve(profile_text) -> candidates_text``. The
caller decides how to query the Chroma index (for example with ``retrieval.Retriever``).
If no function is given, the RAG Retriever task works from the profile alone.

Without a ``route``, all six tasks run, as in the lab design. With a route (see ``router.py``), only the tasks that
route needs run, and the final report is limited to that route's scope. A task starts as soon as the tasks it reads
have finished. In the full design, the trend, food style and nutrition analyses run at the same time.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Mapping, Optional, Sequence

from ..ingestion.extraction import _strip_code_fences
from ..llm import ChatLLM
from .prompts import agent_system_prompt, task_user_message
from .router import SCOPE_BY_ROUTE, tasks_for
from .specs import AGENTS, TASKS, TaskSpec

NO_RETRIEVAL = (
    "(Retrieval is turned off for this run, so no index was queried. Base your work on the user profile alone, "
    "and don't describe these results as coming from the index.)"
)
NO_RECIPES_NEEDED = "(Recipes aren't part of this request.)"
NO_RECIPE_SEARCH = "(No recipe collection was searched for this run.)"

DEFAULT_WORKERS = 4

Retrieve = Callable[[str], str]
# Finds full recipes for the request. It is given the profile, and the chat binds it to the user's message.
Recipes = Callable[[str], str]


@dataclass
class WorkflowResult:
    """The output of every task, keyed by task key, in the order they finished."""

    outputs: Dict[str, str] = field(default_factory=dict)

    @property
    def recommendations(self) -> str:
        """The reply to show: the Recommendation Expert's report, with a fit note above it when the reviewer found gaps."""
        draft = self.outputs["generate_recommendations"]
        note = fit_note(self.outputs.get("check_fit", ""))
        return f"{note}\n\n{draft}" if note else draft


def fit_note(raw: str) -> str:
    """The note from the fit reviewer, or an empty string. Anything unreadable, or an exact match, gives no note.

    The note is shown above the draft and the draft itself is never changed, so recipe steps stay as written.
    """
    if not raw:
        return ""
    try:
        data = json.loads(_strip_code_fences(raw))
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(data, dict) or data.get("match") == "exact":
        return ""
    note = data.get("note")
    return note.strip() if isinstance(note, str) else ""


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


def _plan(route: Optional[str], preferences: Optional[Mapping]) -> tuple[TaskSpec, ...]:
    """The tasks to run, in the lab's order. The report reads only the outputs in the plan, plus the recipes and scope."""
    keys = tasks_for(route, preferences) if route is not None else tuple(task.key for task in TASKS)
    planned = []
    for task in TASKS:
        if task.key not in keys:
            continue
        if task.key == "generate_recommendations":
            inputs = tuple(key for key in task.inputs if key in keys) + ("recipes", "scope")
            task = replace(task, inputs=inputs)
        if task.key == "check_fit":
            # The reviewer reads the request, the draft, the recipes, and the restaurant candidates when they were fetched.
            candidates = ("retrieve_candidates",) if "retrieve_candidates" in keys else ()
            task = replace(task, inputs=("user_data", "generate_recommendations", "recipes") + candidates)
        planned.append(task)
    return tuple(planned)


def _recipes_for_report(route: Optional[str], recipes: Optional[Recipes], profile: str) -> str:
    """The full recipes for the report: none for a restaurant request, and a note when no collection is searched."""
    if route == "restaurant":
        return NO_RECIPES_NEEDED
    if recipes is None:
        return NO_RECIPE_SEARCH
    return recipes(profile)


def run_recommendation_workflow(
    llm: ChatLLM,
    user_data: str,
    retrieve: Optional[Retrieve] = None,
    light_llm: Optional[ChatLLM] = None,
    route: Optional[str] = None,
    preferences: Optional[Mapping] = None,
    workers: int = DEFAULT_WORKERS,
    recipes: Optional[Recipes] = None,
) -> WorkflowResult:
    """Run the planned tasks and return every output.

    1. The User Profile Generator reads ``user_data`` and writes a profile.
    2. ``retrieve`` (if given) gets candidates for that profile. The RAG Retriever then filters them.
    3. The trend, food style and nutrition agents each read the profile and the candidates. They run at the same time.
    4. The Recommendation Expert reads all of the above and writes the final report.

    ``route`` and ``preferences`` choose which tasks run (see ``router.py``). Leave ``route`` as None to run all six.
    """
    plan = _plan(route, preferences)
    plan_keys = {task.key for task in plan}
    result = WorkflowResult()
    context: Dict[str, str] = {"user_data": user_data, "scope": SCOPE_BY_ROUTE[route or "both"]}

    def run_one(task: TaskSpec, snapshot: Dict[str, str]) -> str:
        if task.key == "retrieve_candidates":
            # Fetch candidates just before the RAG Retriever runs, using the profile from step 1.
            profile = snapshot["generate_profile"]
            snapshot = {**snapshot, "candidates": retrieve(profile) if retrieve else NO_RETRIEVAL}
        if task.key in ("generate_recommendations", "check_fit"):
            snapshot = {**snapshot, "recipes": _recipes_for_report(route, recipes, snapshot["generate_profile"])}
        return run_task(llm, task, snapshot, light_llm=light_llm)

    pending = list(plan)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while pending:
            ready = [t for t in pending if all(dep in result.outputs for dep in t.inputs if dep in plan_keys)]
            if not ready:
                raise RuntimeError(f"Task dependencies can't be met for: {[t.key for t in pending]}")
            snapshot = dict(context)
            futures = [(task, pool.submit(run_one, task, snapshot)) for task in ready]
            for task, future in futures:
                output = future.result()
                result.outputs[task.key] = output
                context[task.key] = output
            pending = [t for t in pending if t.key not in result.outputs]

    return result
