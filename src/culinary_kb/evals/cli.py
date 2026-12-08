"""The ``eval`` command: runs the behaviour scenarios against the chat bot, times each step, and prints the results."""

from __future__ import annotations

import argparse
import sys
import time

from .scenarios import SCENARIOS


def add_eval_parser(sub) -> None:
    ev = sub.add_parser("eval", help="Test the chat bot's behaviour and latency with scenarios and an LLM judge")
    ev.add_argument("--only", default="", help="Comma-separated scenario ids to run (default: all)")
    ev.add_argument("--list", action="store_true", help="List the scenario ids and exit")
    ev.add_argument("--test", choices=["test1", "test2", "casual", "offer"], default=None, help="Run only Test 1 (single messages), Test 2 (conversations), the casual suite or the offer suite")
    ev.add_argument("--no-retrieve", action="store_true", help="Run without the index (retrieval is on by default, as in chat)")
    ev.add_argument("--db", default="data/processed/chroma", help="Chroma folder")
    ev.add_argument("--recipes", default="data/processed/augmented_food_recipe.json", help="Recipe file the bot searches, as chat does")
    ev.add_argument("--k", type=int, default=20, help="Candidate restaurants to fetch from the index")
    ev.add_argument("--restaurants", default="data/processed/structured_restaurant_data.json", help="Restaurant file; its names are the grounding list")
    ev.add_argument("--judge-model", default=None, help="Model that judges the replies (default: LLM_MODEL)")
    ev.add_argument("--workers", type=int, default=1, help="Scenarios to run at the same time. Keep at 1 for accurate latency.")
    ev.add_argument("--out", default="data/processed/evals", help="Folder for the JSON report")
    ev.add_argument("--steps", action="store_true", help="Print every agent's output for each scenario, to find where an agent goes wrong")
    ev.add_argument(
        "--architecture",
        choices=["agents", "generator-critic"],
        default="agents",
        help="agents: router and specialised agents (v0.5.2). generator-critic: one writer and one reviewer (experiment)",
    )
    ev.add_argument(
        "--offer-recipes",
        action="store_true",
        help="With --architecture generator-critic: offer the full recipe before printing it, when suggesting dishes",
    )
    ev.add_argument("--ask-when-vague", action="store_true", help="Run the bot with clarifying questions on (chat --ask-when-vague)")


def run_eval_command(args: argparse.Namespace, settings_loader) -> int:
    if args.list:
        for scenario in SCENARIOS:
            print(f"{scenario.id:<42} {scenario.expected_intent:<14} {scenario.message}")
        return 0

    from ..agents.specs import DEFAULT_LIGHT_MODEL
    from ..chat.bot import answer_message, make_recommender
    from ..chat.dialogue import Grounding, answer_dialogue
    from ..chat.recipes import make_recipe_search
    from ..chat.search import make_chat_search
    from ..llm import build_llm
    from .runner import (
        format_latency,
        format_steps,
        format_suites,
        format_table,
        format_tokens,
        load_restaurant_names,
        run_scenarios,
        summarize,
        write_report,
    )
    from .scenarios import suite_of
    from .timing import TimedLLM, timed_search

    try:
        settings = settings_loader()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    wanted = {item.strip() for item in args.only.split(",") if item.strip()}
    scenarios = [s for s in SCENARIOS if not wanted or s.id in wanted]
    if args.test:
        scenarios = [s for s in scenarios if suite_of(s) == args.test]
    unknown = wanted - {s.id for s in SCENARIOS}
    if unknown:
        print(f"Unknown scenario ids: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2

    retrieve = not args.no_retrieve
    search = None
    load_seconds = 0.0
    if retrieve:
        # Loading the index and embedding models happens once, before any request. It is not part of request latency.
        started = time.perf_counter()
        try:
            search = make_chat_search(args.db, args.k)
        except Exception as exc:
            print(f"Could not load the index at {args.db}: {exc}. Run `index` first, or use --no-retrieve.", file=sys.stderr)
            return 2
        load_seconds = round(time.perf_counter() - started, 2)

    # The bot runs on the same light model as `chat`, so the eval tests what users get.
    bot_llm = build_llm(settings, DEFAULT_LIGHT_MODEL)
    judge_model = args.judge_model or settings.model_id
    judge_llm = build_llm(settings, judge_model)
    names = load_restaurant_names(args.restaurants)
    recipe_search = make_recipe_search(args.recipes)

    dialogue = args.architecture == "generator-critic"

    def make_bot(timeline):
        llm = TimedLLM(bot_llm, timeline)
        timed = timed_search(search, timeline) if search else None
        if dialogue:
            return llm, Grounding(timed, recipe_search, offer_recipes=args.offer_recipes, on_outputs=timeline.outputs.update)
        return llm, make_recommender(llm, timed, recipe_search, on_outputs=timeline.outputs.update)

    print(
        f"Running {len(scenarios)} scenarios (bot: {DEFAULT_LIGHT_MODEL}, judge: {judge_model}, "
        f"retrieval: {'on' if retrieve else 'off'}, workers: {args.workers}, architecture: {args.architecture})"
    )
    if args.workers > 1:
        print("Note: with more than one worker, scenarios slow each other down, so the latency numbers are inflated.")
    results = run_scenarios(scenarios, make_bot, judge_llm, names, workers=args.workers,
        allow_vague=args.ask_when_vague, answer_fn=answer_dialogue if dialogue else answer_message,
    )

    if args.steps:
        print(format_steps(results))
        print()
    print(format_table(results))
    print()
    print(format_suites(results))
    print()
    print(format_latency(results))
    print()
    print(format_tokens(results))
    settings_used = {
        "bot_model": DEFAULT_LIGHT_MODEL,
        "judge_model": judge_model,
        "retrieve": retrieve,
        "index_load_seconds": load_seconds,
        "restaurants_file": args.restaurants,
        "restaurant_count": len(names),
        "scenario_count": len(scenarios),
        "workers": args.workers,
        "ask_when_vague": args.ask_when_vague,
        "architecture": args.architecture,
        "offer_recipes": args.offer_recipes,
    }
    path = write_report(results, args.out, settings_used)
    print(f"Report: {path}")
    return 0 if summarize(results)["pass"] == len(results) else 1
