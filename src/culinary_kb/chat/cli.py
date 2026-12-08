"""The ``chat`` command: launches the Gradio chatbot on this machine."""

from __future__ import annotations

import argparse
import sys

from ..agents.specs import DEFAULT_LIGHT_MODEL
from .app import build_app
from .bot import make_recommender
from .recipes import DEFAULT_RECIPES, make_recipe_search
from .search import make_chat_search
from .database import add_recipe_entry, add_restaurant_entry

DEFAULT_RESTAURANTS = "data/processed/structured_restaurant_data.json"


def add_chat_parser(sub) -> None:
    chat = sub.add_parser("chat", help="Open the chatbot in your browser (module 3, lab 3). Needs the ui extra.")
    chat.add_argument("--port", type=int, default=7860, help="Port for the local web page")
    chat.add_argument("--retrieve", action="store_true", help="Give the agents candidates from the index (needs the index extra)")
    chat.add_argument("--db", default="data/processed/chroma", help="Chroma folder, used with --retrieve")
    chat.add_argument("--recipes", default=DEFAULT_RECIPES, help="Recipe file with ingredients and steps; the chat searches it for recipes")
    chat.add_argument("--k", type=int, default=20, help="Candidate restaurants to fetch, used with --retrieve")
    chat.add_argument(
        "--restaurants",
        default=DEFAULT_RESTAURANTS,
        help="Restaurant file the Add Restaurant tab writes to",
    )
    chat.add_argument(
        "--architecture",
        choices=["agents", "generator-critic"],
        default="agents",
        help="agents: router and specialised agents (default). generator-critic: one writer and one reviewer (experiment)",
    )
    chat.add_argument(
        "--offer-recipes",
        action="store_true",
        help="With --architecture generator-critic: offer the full recipe before printing it, when suggesting dishes",
    )
    chat.add_argument(
        "--ask-when-vague",
        action="store_true",
        help="Ask clarifying questions when a request is too vague to recommend from, instead of guessing",
    )


def run_chat(args: argparse.Namespace, settings_loader) -> int:
    """Start the app. It serves on 127.0.0.1 only, so other computers on the network can't reach it."""
    try:
        import gradio  # noqa: F401
    except ImportError:
        print('Gradio is not installed. Install it with: pip install -e ".[ui]"', file=sys.stderr)
        return 2

    try:
        settings = settings_loader()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    from ..llm import build_llm

    llm = build_llm(settings, DEFAULT_LIGHT_MODEL)  # the light model keeps the chat cheap
    search = make_chat_search(args.db, args.k) if args.retrieve else None
    recipe_search = make_recipe_search(args.recipes)
    answer_fn = None
    if args.architecture == "generator-critic":
        from .dialogue import Grounding, answer_dialogue

        recommend = Grounding(search, recipe_search, offer_recipes=args.offer_recipes)
        answer_fn = answer_dialogue
    else:
        recommend = make_recommender(llm, search, recipe_search)

    def add_restaurant(name, cuisine, price, location, description):
        return add_restaurant_entry(name, cuisine, price, location, description, llm=llm, path=args.restaurants)

    demo = build_app(llm, recommend, add_restaurant, add_recipe_entry, allow_vague=args.ask_when_vague, answer_fn=answer_fn)
    print(f"Chatbot running at http://127.0.0.1:{args.port} (press Ctrl+C to stop)")
    demo.launch(server_name="127.0.0.1", server_port=args.port)
    return 0
