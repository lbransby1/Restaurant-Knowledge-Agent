"""Specialized agents for restaurant and recipe recommendations (course lab M3L1)."""

from .prompts import agent_system_prompt, task_user_message
from .router import ROUTES, route_for_intent, tasks_for
from .specs import AGENTS, TASKS, TASKS_BY_KEY, AgentSpec, TaskSpec
from .workflow import WorkflowResult, run_recommendation_workflow, run_task

__all__ = [
    "AGENTS",
    "TASKS",
    "TASKS_BY_KEY",
    "AgentSpec",
    "TaskSpec",
    "ROUTES",
    "WorkflowResult",
    "route_for_intent",
    "tasks_for",
    "agent_system_prompt",
    "run_recommendation_workflow",
    "run_task",
    "task_user_message",
]
