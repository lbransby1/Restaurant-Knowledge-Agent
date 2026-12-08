"""Runs the scenarios through the chat bot, checks each reply, times each step, and writes a report.

Each scenario gets three checks:
- routing: the intent the bot chose matches ``expected_intent`` (deterministic).
- restaurant names: a recipe, help, or database reply names no restaurant (deterministic).
- judge: the LLM judge checks scope, rubric and grounding (see ``judge.py``).

A scenario passes only if all three pass. The judge's own failures are reported as errors, not as passes.

Timing covers the bot only: the wall-clock time for ``answer_message``, with each model call and the retrieval
step timed inside it. The judge's time is recorded separately, so it doesn't count toward bot latency.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Tuple

from ..agents.specs import TASKS
from ..chat.bot import Answer, answer_message
from ..llm import ChatLLM
from .judge import JudgeVerdict, judge_reply
from .scenarios import SUITE_NAMES, Scenario, suite_of
from .timing import TimedLLM, Timeline, latency_stats

# Intents whose replies must not name a restaurant. Restaurant and "both" replies may name restaurants.
NO_RESTAURANT_INTENTS = {"recipe", "clarification", "database", "vague"}
MIN_NAME_LENGTH = 5  # shorter names ("Cafe", "Bar") match ordinary words and would give false alarms

Recommend = Callable[[str, dict, str], str]
# Builds the bot for one scenario. It receives that scenario's timeline and returns (model, recommender).
BotFactory = Callable[[Timeline], Tuple[ChatLLM, Recommend]]
# Answers one message: (message, model, recommender, history, allow_vague) -> Answer. ``answer_message`` is the agents
# design. ``chat.dialogue.answer_dialogue`` is the generator + critic experiment, and takes its Grounding in the
# recommender slot.
AnswerFn = Callable[..., Answer]

LATENCY_STAGES = ("total", "retrieval", "intent", "preferences", "generator", "critic")


@dataclass
class ScenarioResult:
    id: str
    category: str
    message: str
    expected_intent: str
    actual_intent: str
    reply: str
    routing_ok: bool
    named_restaurants: list[str]
    names_ok: bool
    verdict: Optional[JudgeVerdict]
    seconds: float  # bot time for this request (same as timings["total"])
    error: str = ""
    timings: dict = field(default_factory=dict)  # see Timeline.summary, plus judge_seconds
    suite: str = "test1"  # "test1" (single messages), "test2" (conversations), "casual" or "offer"
    outputs: dict = field(default_factory=dict)  # every agent task's output for this request, by task key

    @property
    def passed(self) -> bool:
        return (
            not self.error
            and self.routing_ok
            and self.names_ok
            and self.verdict is not None
            and self.verdict.passed
        )

    @property
    def status(self) -> str:
        if self.error or (self.verdict is not None and self.verdict.error):
            return "error"
        return "pass" if self.passed else "fail"

    def failures(self) -> list[str]:
        reasons = []
        if self.error:
            reasons.append(f"bot error: {self.error}")
        if not self.routing_ok:
            reasons.append(f"routed as '{self.actual_intent}', expected '{self.expected_intent}'")
        if not self.names_ok:
            reasons.append(f"named restaurants where none belong: {', '.join(self.named_restaurants)}")
        if self.verdict is not None:
            if self.verdict.error:
                reasons.append(f"judge error: {self.verdict.error}")
            else:
                if not self.verdict.scope_ok:
                    reasons.append("scope: wrong kind of help")
                if not self.verdict.rubric_ok:
                    reasons.append("rubric: a point was missed or broken")
                if not self.verdict.grounded_ok:
                    reasons.append("grounding: named a restaurant not in the database")
                if self.verdict.explanation and self.verdict.explanation != "OK":
                    reasons.append(f"judge: {self.verdict.explanation}")
        return reasons


def named_restaurants(reply: str, restaurant_names: Iterable[str]) -> list[str]:
    """Restaurant names that appear in ``reply`` (case-insensitive substring match, names of 5+ characters)."""
    lowered = reply.lower()
    found = []
    for name in restaurant_names:
        if len(name) >= MIN_NAME_LENGTH and name.lower() in lowered and name not in found:
            found.append(name)
    return found


def run_scenario(
    scenario: Scenario,
    bot: BotFactory,
    judge: ChatLLM,
    restaurant_names: Sequence[str],
    allow_vague: bool = False,
    answer_fn: AnswerFn = answer_message,
) -> ScenarioResult:
    timeline = Timeline()
    bot_llm, recommend = bot(timeline)

    started = time.perf_counter()
    answer: Answer = answer_fn(
        scenario.message, bot_llm, recommend, history=scenario.history, allow_vague=allow_vague
    )
    total = time.perf_counter() - started
    timings = timeline.summary(total)

    mentioned = named_restaurants(answer.reply, restaurant_names)
    names_ok = not (scenario.expected_intent in NO_RESTAURANT_INTENTS and mentioned)

    verdict = None
    error = ""
    if answer.intent == "error":
        error = answer.reply
    else:
        judge_timeline = Timeline()
        judge_started = time.perf_counter()
        verdict = judge_reply(TimedLLM(judge, judge_timeline), scenario, answer.reply, restaurant_names)
        timings["judge_seconds"] = round(time.perf_counter() - judge_started, 3)
        timings["judge_input_tokens"] = judge_timeline.summary(0.0)["input_tokens"]
        timings["judge_output_tokens"] = judge_timeline.summary(0.0)["output_tokens"]

    return ScenarioResult(
        id=scenario.id,
        category=scenario.category,
        message=scenario.message,
        expected_intent=scenario.expected_intent,
        actual_intent=answer.intent,
        reply=answer.reply,
        routing_ok=answer.intent == scenario.expected_intent,
        named_restaurants=mentioned,
        names_ok=names_ok,
        verdict=verdict,
        seconds=timings["total"],
        error=error,
        timings=timings,
        suite=suite_of(scenario),
        outputs=dict(timeline.outputs),
    )


def run_scenarios(
    scenarios: Sequence[Scenario],
    bot: BotFactory,
    judge: ChatLLM,
    restaurant_names: Sequence[str],
    workers: int = 1,
    allow_vague: bool = False,
    answer_fn: AnswerFn = answer_message,
) -> list[ScenarioResult]:
    """Run the scenarios, ``workers`` at a time. Results come back in the order given.

    Use ``workers=1`` when measuring latency: scenarios running at the same time slow each other down.
    ``allow_vague`` runs the bot with clarifying questions on (``--ask-when-vague``).
    """
    if workers <= 1:
        return [run_scenario(s, bot, judge, restaurant_names, allow_vague, answer_fn) for s in scenarios]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_scenario, s, bot, judge, restaurant_names, allow_vague, answer_fn) for s in scenarios]
        return [future.result() for future in futures]


def fixed_bot(llm: ChatLLM, recommend: Recommend) -> BotFactory:
    """A bot factory for a model and recommender that don't depend on the scenario (used by tests and simple runs)."""
    return lambda timeline: (TimedLLM(llm, timeline), recommend)


def summarize(results: Sequence[ScenarioResult]) -> dict:
    counts = {"pass": 0, "fail": 0, "error": 0}
    for result in results:
        counts[result.status] += 1
    return {"total": len(results), **counts, "routing_failures": sum(not r.routing_ok for r in results)}


def suite_summary(results: Sequence[ScenarioResult]) -> dict:
    """The score for each test: passed and total, and the percentage. A test with no scenarios run is left out."""
    out = {}
    for key in ("test1", "test2", "casual", "offer"):
        group = [r for r in results if r.suite == key]
        if not group:
            continue
        passed = sum(r.passed for r in group)
        out[key] = {
            "name": SUITE_NAMES[key],
            "passed": passed,
            "total": len(group),
            "percent": round(100 * passed / len(group), 1),
        }
    return out


def format_steps(results: Sequence[ScenarioResult]) -> str:
    """Every agent's output for each scenario, then the final reply and the verdict. For finding where an agent goes wrong."""
    blocks = []
    for r in results:
        lines = [
            "=" * 80,
            f"{r.id}  [{r.status}]  intent: {r.actual_intent}",
            f"message: {r.message}",
        ]
        for key, text in r.outputs.items():
            lines += [f"--- {key} ---", text]
        lines += ["--- final reply ---", r.reply]
        if r.failures():
            lines.append("--- failures: " + "; ".join(r.failures()))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_suites(results: Sequence[ScenarioResult]) -> str:
    summary = suite_summary(results)
    if not summary:
        return "No scores (no scenarios ran)."
    lines = ["Scores by test"]
    for key, s in summary.items():
        lines.append(f"{s['name']:<28} {s['passed']:>3} / {s['total']:<3} {s['percent']:>5.1f}%")
    return "\n".join(lines)


def latency_summary(results: Sequence[ScenarioResult]) -> dict:
    """Median, 90th percentile and max bot time for each stage, over the requests that reached the bot's answer."""
    timed = [r.timings for r in results if r.timings and not r.error]
    if not timed:
        return {}
    out = {}
    for stage in LATENCY_STAGES:
        values = [t[stage] for t in timed if stage in t]
        if values:
            out[stage] = latency_stats(values)
    for task in TASKS:
        values = [t["tasks"][task.key] for t in timed if task.key in t.get("tasks", {})]
        if values:
            out[f"task:{task.key}"] = latency_stats(values)
    judge_values = [t["judge_seconds"] for t in timed if "judge_seconds" in t]
    if judge_values:
        out["judge"] = latency_stats(judge_values)
    return out


def write_report(results: Sequence[ScenarioResult], directory: str | Path, settings: dict) -> Path:
    """Write the full results (every reply and every timing) to a timestamped JSON file. Returns its path."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    payload = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "summary": summarize(results),
        "suites": suite_summary(results),
        "latency": latency_summary(results),
        "tokens": token_summary(results),
        "results": [
            {
                **{k: v for k, v in asdict(r).items() if k != "verdict"},
                "status": r.status,
                "failures": r.failures(),
                "verdict": asdict(r.verdict) if r.verdict else None,
            }
            for r in results
        ],
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def format_table(results: Sequence[ScenarioResult]) -> str:
    lines = [f"{'STATUS':<6}  {'ID':<38} {'EXPECT':<14} {'GOT':<14} {'BOT s':>6}  REASON"]
    for r in results:
        reason = "; ".join(r.failures())[:90] if r.status != "pass" else ""
        lines.append(
            f"{r.status.upper():<6}  {r.id:<38} {r.expected_intent:<14} {r.actual_intent:<14} "
            f"{r.seconds:>6.1f}  {reason}"
        )
    s = summarize(results)
    lines.append("")
    lines.append(f"{s['pass']} passed, {s['fail']} failed, {s['error']} errors, of {s['total']} scenarios")
    return "\n".join(lines)


def format_latency(results: Sequence[ScenarioResult]) -> str:
    """A table of bot time per stage: median, 90th percentile and max, in seconds."""
    stats = latency_summary(results)
    if not stats:
        return "No latency data (every request failed before the bot answered)."
    lines = [f"Latency, bot time in seconds (n={stats['total']['n']} requests)", f"{'stage':<26} {'median':>8} {'p90':>8} {'max':>8}"]
    for stage, s in stats.items():
        lines.append(f"{stage:<26} {s['median']:>8.2f} {s['p90']:>8.2f} {s['max']:>8.2f}")
    return "\n".join(lines)


def token_summary(results: Sequence[ScenarioResult]) -> dict:
    """Input and output tokens per stage (median, 90th percentile, max), over the requests that reached the bot.

    The last row, ``request``, is the bot's total for one request (all stages added together). The judge is listed
    separately and isn't part of the request total.
    """
    timed = [r.timings for r in results if r.timings and not r.error]
    if not timed:
        return {}
    labels = ["intent", "preferences", "generator", "critic"] + [f"task:{task.key}" for task in TASKS]
    out = {}
    for label in labels:
        rows = [t["stage_tokens"][label] for t in timed if label in t.get("stage_tokens", {})]
        if rows:
            out[label] = {
                "input": latency_stats([row["input"] for row in rows]),
                "output": latency_stats([row["output"] for row in rows]),
            }
    judge_in = [t["judge_input_tokens"] for t in timed if "judge_input_tokens" in t]
    if judge_in:
        out["judge"] = {
            "input": latency_stats(judge_in),
            "output": latency_stats([t["judge_output_tokens"] for t in timed if "judge_output_tokens" in t]),
        }
    out["request"] = {
        "input": latency_stats([t["input_tokens"] for t in timed]),
        "output": latency_stats([t["output_tokens"] for t in timed]),
    }
    out["cut_off"] = sum(len(t.get("cut_off", [])) for t in timed)
    return out


def format_tokens(results: Sequence[ScenarioResult]) -> str:
    """A table of tokens per stage: input and output, each with median and max."""
    stats = token_summary(results)
    if not stats:
        return "No token data (every request failed before the bot answered)."
    n = stats["request"]["input"]["n"]
    lines = [
        f"Tokens per stage (n={n} requests)",
        f"{'stage':<26} {'in median':>10} {'in max':>8} {'out median':>11} {'out max':>8}",
    ]
    for stage, s in stats.items():
        if stage == "cut_off":
            continue
        if stage == "request":
            lines.append("-" * 67)
        label = "request total" if stage == "request" else stage
        lines.append(
            f"{label:<26} {s['input']['median']:>10.0f} {s['input']['max']:>8.0f} "
            f"{s['output']['median']:>11.0f} {s['output']['max']:>8.0f}"
        )
    lines.append(f"Replies cut off at the output limit: {stats['cut_off']}")
    return "\n".join(lines)


def load_restaurant_names(path: str | Path) -> list[str]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return [record["name"] for record in records if record.get("name")]
