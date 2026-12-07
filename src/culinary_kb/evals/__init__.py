"""Behaviour tests for the chat bot: scenarios, an LLM judge, and a runner (``python -m culinary_kb eval``)."""

from .judge import JudgeVerdict, parse_verdict
from .runner import ScenarioResult, named_restaurants, run_scenario, run_scenarios, summarize
from .scenarios import SCENARIOS, SCOPE_BY_INTENT, Scenario

__all__ = [
    "JudgeVerdict",
    "SCENARIOS",
    "SCOPE_BY_INTENT",
    "Scenario",
    "ScenarioResult",
    "named_restaurants",
    "parse_verdict",
    "run_scenario",
    "run_scenarios",
    "summarize",
]
