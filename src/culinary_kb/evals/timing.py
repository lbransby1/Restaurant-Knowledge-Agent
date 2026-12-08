"""Measures how long each step of one chat request takes, and how many tokens each step uses."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..agents.prompts import agent_system_prompt
from ..agents.specs import AGENTS, TASKS
from ..llm import ChatLLM

Search = Callable[[str, dict], str]


@dataclass
class Timeline:
    """Timings for one request. Each model call is labelled by the step it belongs to."""

    calls: list[tuple[str, float]] = field(default_factory=list)
    tokens: list[tuple[str, int, int]] = field(default_factory=list)  # (label, input tokens, output tokens)
    cut_off: list[str] = field(default_factory=list)  # labels of replies that hit the output limit
    retrieval_seconds: float = 0.0
    # Every agent task's output for this request, keyed by task (see WorkflowResult.outputs).
    outputs: dict = field(default_factory=dict)

    def summary(self, total_seconds: float) -> dict:
        """The timings as a plain dict: the wall-clock total, retrieval, one entry per stage, and each task."""
        out: dict = {
            "total": round(total_seconds, 3),
            "retrieval": round(self.retrieval_seconds, 3),
            "model_calls": len(self.calls),
            "model_seconds": round(sum(seconds for _, seconds in self.calls), 3),
            "tasks": {},
            "stage_tokens": {},
            "input_tokens": sum(i for _, i, _ in self.tokens),
            "output_tokens": sum(o for _, _, o in self.tokens),
            "cut_off": list(self.cut_off),
        }
        for label, seconds in self.calls:
            if label.startswith("task:"):
                out["tasks"][label[len("task:"):]] = round(seconds, 3)
            else:
                out[label] = round(out.get(label, 0.0) + seconds, 3)
        for label, input_tokens, output_tokens in self.tokens:
            entry = out["stage_tokens"].setdefault(label, {"input": 0, "output": 0})
            entry["input"] += input_tokens
            entry["output"] += output_tokens
        return out


def label_for(system_msg: str) -> str:
    """Name the step a model call belongs to, from its system prompt."""
    if "intent classifier" in system_msg:
        return "intent"
    if "preference extractor" in system_msg:
        return "preferences"
    if "strict QA judge" in system_msg:
        return "judge"
    if "warm, knowledgeable food expert chatting" in system_msg:  # chat.dialogue.GENERATOR_SYSTEM
        return "generator"
    if "editor who checks a draft reply" in system_msg:  # chat.dialogue.CRITIC_SYSTEM
        return "critic"
    for task in TASKS:
        if agent_system_prompt(AGENTS[task.agent]) == system_msg:
            return f"task:{task.key}"
    return "other"


class TimedLLM:
    """Wraps a ``ChatLLM`` and records how long each text call takes, and its tokens when the client reports them."""

    def __init__(self, inner: ChatLLM, timeline: Timeline) -> None:
        self._inner = inner
        self._timeline = timeline

    def chat(self, system_msg: str, user_msg: str) -> str:
        label = label_for(system_msg)
        started = time.perf_counter()
        try:
            if hasattr(self._inner, "chat_usage"):
                text, usage = self._inner.chat_usage(system_msg, user_msg)
                self._timeline.tokens.append((label, usage.input_tokens, usage.output_tokens))
                if usage.truncated:
                    self._timeline.cut_off.append(label)
                return text
            return self._inner.chat(system_msg, user_msg)
        finally:
            self._timeline.calls.append((label, time.perf_counter() - started))

    def chat_with_image(self, system_msg: str, user_msg: str, image_bytes: bytes) -> str:
        started = time.perf_counter()
        try:
            return self._inner.chat_with_image(system_msg, user_msg, image_bytes)
        finally:
            self._timeline.calls.append((label_for(system_msg), time.perf_counter() - started))


def timed_search(search: Search, timeline: Timeline) -> Search:
    """Wraps the retrieval function so its time is added to the timeline."""

    def timed(message: str, preferences: dict) -> str:
        started = time.perf_counter()
        try:
            return search(message, preferences)
        finally:
            timeline.retrieval_seconds += time.perf_counter() - started

    return timed


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile. ``fraction`` is 0.5 for the median and 0.9 for the 90th percentile."""
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def latency_stats(values: Sequence[float]) -> dict:
    """Count, median, 90th percentile and max of a list of numbers (seconds or tokens)."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "n": len(values),
        "median": round(median, 3),
        "p90": round(percentile(values, 0.9), 3),
        "max": round(ordered[-1], 3),
    }
