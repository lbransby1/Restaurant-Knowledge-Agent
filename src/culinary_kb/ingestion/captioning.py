"""Lab 2: caption food images and review images with Claude, then augment the JSON records."""

from __future__ import annotations

import ast
import json
import logging
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from ..llm import ChatLLM
from ..storage import write_json_atomic

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 20

_RECIPE_SYSTEM = """You are a culinary expert who writes accurate, concise captions for food photos.
Describe only what is visible: the main ingredients, the cooking style, the presentation and the apparent portion size.
Do not guess at flavours, origins or preparation steps you cannot see.
Write 2-3 sentences of plain prose. No headings, lists or preamble."""

_REVIEW_SYSTEM = """You are a culinary expert who captions restaurant photos using a customer's review as context.
Describe what the image shows, and use the review only to point out details the customer mentions that are also visible.
Do not add anything the image does not show.
Write 2-3 sentences of plain prose. No headings, lists or preamble."""


def recipe_caption_prompt(food_name: str) -> Tuple[str, str]:
    """Return (system_message, user_prompt) for captioning one recipe image."""
    user_prompt = (
        f"This image shows the dish '{food_name}'. "
        "Caption it, focusing on the visible ingredients, cooking style, presentation and portion size."
    )
    return _RECIPE_SYSTEM, user_prompt


def review_caption_prompt(review_text: str) -> Tuple[str, str]:
    """Return (system_message, user_prompt) for captioning a review image with its review as context."""
    user_prompt = (
        "A customer posted this image with the following review:\n"
        f"{review_text}\n\n"
        "Caption the image. Mention the details from the review that the image supports."
    )
    return _REVIEW_SYSTEM, user_prompt


def fetch_image(url: str, retries: int = 3, timeout: float = 10.0) -> bytes:
    """Download an image, retrying with exponential backoff on network errors."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # network errors, HTTP errors, timeouts
            last_error = exc
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {url} after {retries} attempts") from last_error


@dataclass
class CaptionReport:
    total: int = 0
    succeeded: int = 0
    failed: List[dict] = field(default_factory=list)


def caption_recipes(
    recipes_path: str | Path,
    images_dir: str | Path,
    output_path: str | Path,
    llm: ChatLLM,
    limit: int | None = None,
) -> CaptionReport:
    """Add an ``image_description`` field to every recipe that has a matching ``recipe<id>.png``."""
    recipes = json.loads(Path(recipes_path).read_text(encoding="utf-8"))
    if limit is not None:
        recipes = recipes[:limit]

    report = CaptionReport(total=len(recipes))
    images_dir = Path(images_dir)

    for index, recipe in enumerate(recipes):
        image_path = images_dir / f"recipe{recipe['id']}.png"
        try:
            system_msg, user_msg = recipe_caption_prompt(recipe["name"])
            recipe["image_description"] = llm.chat_with_image(system_msg, user_msg, image_path.read_bytes()).strip()
            report.succeeded += 1
        except Exception as exc:  # keep going; record the failure for review
            logger.error("Recipe %s (%s) failed: %s", recipe["id"], recipe["name"], exc)
            report.failed.append({"id": recipe["id"], "name": recipe["name"], "error": str(exc)})

        if (index + 1) % PROGRESS_EVERY == 0:
            logger.info("%d / %d recipes processed", index + 1, report.total)

    write_json_atomic(Path(output_path), recipes)
    logger.info("Recipes done: %d captioned, %d failed, written to %s",
                report.succeeded, len(report.failed), output_path)
    return report


def _review_image_urls(review: dict) -> List[str]:
    """The dataset stores image URLs as a string that looks like a Python list."""
    raw = review.get("images") or []
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            logger.warning("Review %s has an unreadable images field: %r", review.get("reviewId"), raw)
            return []
    return [url for url in raw if isinstance(url, str) and url]


def caption_reviews(
    reviews_path: str | Path,
    output_path: str | Path,
    llm: ChatLLM,
    limit: int | None = None,
) -> CaptionReport:
    """Add an ``image_captions`` list to every review, captioning each image with the review text as context."""
    reviews = json.loads(Path(reviews_path).read_text(encoding="utf-8"))
    if limit is not None:
        reviews = reviews[:limit]

    report = CaptionReport(total=len(reviews))

    for index, review in enumerate(reviews):
        review_text = f"{review.get('title', '')}\n{review.get('text', '')}".strip()
        captions: List[str] = []

        for url in _review_image_urls(review):
            try:
                image_bytes = fetch_image(url)
                system_msg, user_msg = review_caption_prompt(review_text)
                captions.append(llm.chat_with_image(system_msg, user_msg, image_bytes).strip())
                report.succeeded += 1
            except Exception as exc:
                logger.error("Review %s, image %s failed: %s", review.get("reviewId"), url, exc)
                report.failed.append({"reviewId": review.get("reviewId"), "url": url, "error": str(exc)})

        review["image_captions"] = captions
        if (index + 1) % PROGRESS_EVERY == 0:
            logger.info("%d / %d reviews processed", index + 1, report.total)

    write_json_atomic(Path(output_path), reviews)
    logger.info("Reviews done: %d images captioned, %d failed, written to %s",
                report.succeeded, len(report.failed), output_path)
    return report
