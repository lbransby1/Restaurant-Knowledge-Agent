"""The ``recommend`` command: runs the six-agent workflow from the terminal.

Three ways to use it:

- ``--dry-run`` prints the system and user messages each task would send, with no API key and no
  network. Use it to check the wiring and the prompts.
- The default calls Claude once per task (six calls).
- ``--retrieve`` adds the RAG Retriever's candidates from the Chroma index. This needs the local
  embedding models (the ``index`` extra) and a built index.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .specs import AGENTS, DEFAULT_LIGHT_MODEL, TASKS
from .workflow import WorkflowResult, run_recommendation_workflow

SECTION_TITLES = {
    "generate_profile": "1. User profile",
    "retrieve_candidates": "2. Retrieved candidates (RAG Retriever)",
    "analyze_trends": "3. Food trends",
    "analyze_food_styles": "4. Food styles",
    "evaluate_nutrition": "5. Nutrition",
    "generate_recommendations": "6. Recommendations",
    "check_fit": "7. Request fit check",
}


class DryRunLLM:
    """Stands in for Claude. It records the messages and returns a placeholder, so no API call is made."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def chat(self, system_msg: str, user_msg: str) -> str:
        self.calls.append((system_msg, user_msg))
        return f"[dry run: output of call {len(self.calls)}]"

    def chat_with_image(self, system_msg: str, user_msg: str, image_bytes: bytes) -> str:  # pragma: no cover
        raise AssertionError("the agent workflow only uses text")


def add_recommend_parser(sub) -> None:
    rec = sub.add_parser(
        "recommend",
        help="Run the six recommendation agents on a user's history (module 3, lab 1)",
    )
    rec.add_argument("user_data", help="Text file with the user's visit history and social media posts")
    rec.add_argument("--retrieve", action="store_true", help="Query the Chroma index for candidates (needs the index extra)")
    rec.add_argument("--db", default="data/processed/chroma", help="Chroma folder, used with --retrieve")
    rec.add_argument("--k", type=int, default=20, help="Candidate restaurants to fetch from the index, used with --retrieve")
    rec.add_argument("--location", default=None, help="Only retrieve restaurants in this location, used with --retrieve")
    rec.add_argument("--steps", action="store_true", help="Print every task's output, not only the final recommendations")
    rec.add_argument("--out", default=None, help="Also write every output to this JSON file")
    rec.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the messages each task would send, without calling Claude (no API key needed)",
    )
    rec.add_argument("--show-prompts", action="store_true", help="With --dry-run, print the full prompts")
    rec.add_argument(
        "--light-model",
        default=DEFAULT_LIGHT_MODEL,
        help="Model for the light tasks (profile, retrieval, trends, food styles, nutrition). Default: %(default)s",
    )
    rec.add_argument(
        "--heavy-model",
        default=None,
        help="Model for any task marked heavy. No task is heavy now, so this has no effect. Default: LLM_MODEL from .env",
    )


def make_retrieve(db: str, k: int, location: Optional[str]):
    from ..retrieval.retriever import Retriever

    retriever = Retriever.from_defaults(db)

    def retrieve(profile: str) -> str:
        hits = retriever.search_restaurants(profile, k=k, location=location)
        if not hits:
            return "(The index returned no restaurants for this profile.)"
        lines = []
        for hit in hits:
            place = hit.metadata.get("location", "")
            lines.append(f"- {hit.metadata.get('name', hit.id)} ({place}), distance {hit.distance:.3f}")
        return "\n".join(lines)

    return retrieve


def _print_dry_run(llm: DryRunLLM, show_prompts: bool, light_model: str, heavy_model: str) -> None:
    print(f"Dry run: {len(llm.calls)} model calls would be made.\n")
    for task, (system_msg, user_msg) in zip(TASKS, llm.calls):
        agent = AGENTS[task.agent]
        model = light_model if task.tier == "light" else heavy_model
        print(f"[{SECTION_TITLES[task.key]}] agent: {agent.role}  model: {model}")
        print(f"  user message: {len(user_msg)} characters, inputs: {', '.join(task.inputs)}")
        if show_prompts:
            print("--- system ---")
            print(system_msg)
            print("--- user ---")
            print(user_msg)
            print()


def _print_result(result: WorkflowResult, steps: bool) -> None:
    for task in TASKS:
        if task.key not in result.outputs:  # a route can leave tasks out
            continue
        if steps or task.key in ("generate_recommendations", "check_fit"):
            print("=" * 80)
            print(SECTION_TITLES[task.key])
            print("=" * 80)
            print(result.outputs[task.key])
            print()


def run_recommend(args: argparse.Namespace, settings_loader) -> int:
    """Run the command. ``settings_loader`` is a zero-argument callable that returns ``Settings``.

    It is only called when a real model is needed, so ``--dry-run`` works without an API key.
    """
    path = Path(args.user_data)
    if not path.is_file():
        print(f"User data file not found: {path}", file=sys.stderr)
        return 2
    user_data = path.read_text(encoding="utf-8")
    if not user_data.strip():
        print(f"User data file is empty: {path}", file=sys.stderr)
        return 2

    if args.dry_run:
        llm = DryRunLLM()
        retrieve = None
        if args.retrieve:
            # Only the retrieval step is real here; the model stays a placeholder.
            retrieve = make_retrieve(args.db, args.k, args.location)
        run_recommendation_workflow(llm, user_data, retrieve=retrieve, light_llm=llm)
        _print_dry_run(llm, args.show_prompts, args.light_model, args.heavy_model or "main model (LLM_MODEL)")
        return 0

    try:
        settings = settings_loader()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    from ..llm import build_llm

    heavy = build_llm(settings, args.heavy_model)
    light = build_llm(settings, args.light_model)
    retrieve = make_retrieve(args.db, args.k, args.location) if args.retrieve else None

    result = run_recommendation_workflow(heavy, user_data, retrieve=retrieve, light_llm=light)
    _print_result(result, args.steps)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.outputs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote all task outputs to {out}")
    return 0
