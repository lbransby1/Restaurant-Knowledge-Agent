"""Command-line entry point: ``python -m culinary_kb <command>``."""

from __future__ import annotations

import argparse
import logging
import sys

from .agents.cli import add_recommend_parser
from .chat.cli import add_chat_parser
from .evals.cli import add_eval_parser
from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="culinary-kb", description="Build the restaurant knowledge base.")
    parser.add_argument("--env-file", default=".env", help="Path to a .env file (optional)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Structure restaurant descriptions into JSON (lab 1)")
    extract.add_argument("--input", default="data/raw/California-Culinary-Map.txt", help="Raw text file")
    extract.add_argument("--output", default="data/processed/structured_restaurant_data.json", help="Output JSON")
    extract.add_argument("--limit", type=int, default=None, help="Only process the first N restaurants")

    recipes = sub.add_parser("caption-recipes", help="Caption recipe images and augment the recipe JSON (lab 2)")
    recipes.add_argument("--recipes", default="data/raw/lab2/Recipes.json")
    recipes.add_argument("--images", default="data/raw/lab2/synthetic_recipe_images", help="Folder of recipe<id>.png")
    recipes.add_argument("--output", default="data/processed/augmented_food_recipe.json")
    recipes.add_argument("--limit", type=int, default=None)

    reviews = sub.add_parser("caption-reviews", help="Caption review images with review context (lab 2)")
    reviews.add_argument("--reviews", default="data/raw/lab2/Synthetic-User-Reviews.json")
    reviews.add_argument("--output", default="data/processed/augmented_user_review.json")
    reviews.add_argument("--limit", type=int, default=None)

    index = sub.add_parser("index", help="Build the Chroma vector index for restaurants and recipe images (module 2)")
    index.add_argument("--restaurants", default="data/processed/structured_restaurant_data.json")
    index.add_argument("--recipes", default="data/processed/augmented_food_recipe.json")
    index.add_argument("--images", default="data/raw/lab2/synthetic_recipe_images")
    index.add_argument("--db", default="data/processed/chroma")

    search = sub.add_parser("search", help="Search restaurants and food images together, with fused ranking (module 2)")
    search.add_argument("query", help="What you are looking for, in plain language")
    search.add_argument("--db", default="data/processed/chroma")
    search.add_argument("--k", type=int, default=5, help="Candidates to fetch from each modality")
    search.add_argument("--top", type=int, default=5, help="Results to show after fusion")
    search.add_argument("--w-text", type=float, default=0.6, help="Weight for restaurant text scores")
    search.add_argument("--w-img", type=float, default=0.4, help="Weight for food image scores")
    search.add_argument("--location", default=None, help="Only restaurants in this location")
    search.add_argument("--cuisine", default=None, help="Only food images with this recipe cuisine")

    manage = sub.add_parser("manage", help="Browse, add, edit and delete restaurants in the database")
    manage.add_argument("--file", default="data/processed/structured_restaurant_data.json")
    manage.add_argument("--backup", default="data/processed/structured_restaurant_data.json.bak")

    add_recommend_parser(sub)
    add_chat_parser(sub)
    add_eval_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to a legacy code page that can't print the menu's emoji.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Quiet the SDK's per-request debug output unless asked for.
    if not args.verbose:
        logging.getLogger("httpx2").setLevel(logging.WARNING)

    # The index and search use local models, so they run before the API key check.
    if args.command == "search":
        from .retrieval.fusion import format_fused, search_fused
        from .retrieval.retriever import Retriever

        retriever = Retriever.from_defaults(args.db)
        rows = search_fused(
            retriever,
            args.query,
            k_text=args.k,
            k_img=args.k,
            w_text=args.w_text,
            w_img=args.w_img,
            location=args.location,
            cuisine=args.cuisine,
            top_n=args.top,
        )
        print(format_fused(rows, title=f"Fused results for: {args.query}"))
        return 0

    if args.command == "recommend":
        from .agents.cli import run_recommend

        return run_recommend(args, lambda: Settings.from_env(args.env_file))

    if args.command == "eval":
        from .evals.cli import run_eval_command

        return run_eval_command(args, lambda: Settings.from_env(args.env_file))

    if args.command == "chat":
        from .chat.cli import run_chat

        return run_chat(args, lambda: Settings.from_env(args.env_file))

    if args.command == "index":
        from .indexing.vector_index import run_index

        return run_index(args.restaurants, args.recipes, args.images, args.db)

    try:
        settings = Settings.from_env(args.env_file)
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    from .llm import build_llm  # imported after config so a config error reports cleanly

    llm = build_llm(settings)

    if args.command == "extract":
        from .ingestion.pipeline import run_pipeline

        report = run_pipeline(args.input, args.output, llm, settings, limit=args.limit)
        return 0 if not report.failed else 1

    if args.command == "caption-recipes":
        from .ingestion.captioning import caption_recipes

        report = caption_recipes(args.recipes, args.images, args.output, llm, limit=args.limit)
        return 0 if not report.failed else 1

    if args.command == "caption-reviews":
        from .ingestion.captioning import caption_reviews

        report = caption_reviews(args.reviews, args.output, llm, limit=args.limit)
        return 0 if not report.failed else 1

    if args.command == "manage":
        from .management.console import manage_restaurants

        manage_restaurants(args.file, args.backup, llm=llm, max_repair_attempts=settings.max_repair_attempts)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
