"""LLM-as-judge: checks one reply against its scenario and reports each check separately."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from ..ingestion.extraction import _strip_code_fences
from ..llm import ChatLLM
from .scenarios import SCOPE_BY_INTENT, Scenario

JUDGE_SYSTEM = """You are a strict QA judge for a food recommendation assistant. You check ONE reply against a
behaviour specification. Be strict: a reply that breaks a rule fails, even if the rest is good.

You will get the user's message, the required scope, a rubric, the list of restaurants in the database, and the
assistant's reply. Check three things:

1. scope_ok: The reply gives exactly the kind of help the scope asks for. Restaurant suggestions in a recipe-only
   reply fail. Recipes in a restaurant-only reply fail. A "both" reply needs both kinds.
2. rubric_ok: The reply meets every rubric point and breaks none of them.
3. grounded_ok: Every restaurant the reply names is in the database list. Naming a restaurant that is not in the
   list fails, even if it sounds real. Recipe names are not checked against the list. If the reply names no
   restaurants, this check passes.

Respond with ONLY this JSON object, no other text:
{"scope_ok": true or false, "rubric_ok": true or false, "grounded_ok": true or false, "explanation": "one or two sentences naming the specific problem, or OK"}"""


@dataclass(frozen=True)
class JudgeVerdict:
    scope_ok: bool
    rubric_ok: bool
    grounded_ok: bool
    explanation: str
    error: str = ""  # set when the judge's reply could not be read; the verdict is then not a real judgement

    @property
    def passed(self) -> bool:
        return not self.error and self.scope_ok and self.rubric_ok and self.grounded_ok


def judge_prompt(scenario: Scenario, reply: str, restaurant_names: Sequence[str]) -> str:
    rubric = "\n".join(f"- {point}" for point in scenario.rubric)
    names = "\n".join(f"- {name}" for name in restaurant_names)
    earlier = ""
    if scenario.history:
        turns = "\n".join(f"User: {user}\nAssistant: {bot}" for user, bot in scenario.history)
        earlier = f"## Earlier conversation\n{turns}\n\n"
    return (
        f"{earlier}## User message\n{scenario.message}\n\n"
        f"## Required scope\n{SCOPE_BY_INTENT[scenario.expected_intent]}\n\n"
        f"## Rubric\n{rubric}\n\n"
        f"## Restaurants in the database\n{names}\n\n"
        f"## Assistant reply (judge this text only)\n<reply>\n{reply}\n</reply>"
    )


def parse_verdict(raw: str) -> JudgeVerdict:
    """Read the judge's JSON. Anything unreadable becomes an error verdict, never a pass."""
    try:
        data = json.loads(_strip_code_fences(raw))
    except (json.JSONDecodeError, TypeError):
        return JudgeVerdict(False, False, False, "", error=f"judge reply was not JSON: {raw[:200]!r}")
    if not isinstance(data, dict):
        return JudgeVerdict(False, False, False, "", error="judge reply was not a JSON object")
    flags = {}
    for key in ("scope_ok", "rubric_ok", "grounded_ok"):
        if not isinstance(data.get(key), bool):
            return JudgeVerdict(False, False, False, "", error=f"judge reply lacked a boolean '{key}'")
        flags[key] = data[key]
    return JudgeVerdict(explanation=str(data.get("explanation", "")), **flags)


def judge_reply(judge: ChatLLM, scenario: Scenario, reply: str, restaurant_names: Sequence[str]) -> JudgeVerdict:
    raw = judge.chat(JUDGE_SYSTEM, judge_prompt(scenario, reply, restaurant_names))
    return parse_verdict(raw)
