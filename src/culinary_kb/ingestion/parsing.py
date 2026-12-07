"""Loading and splitting the raw restaurant text file."""

from __future__ import annotations

from pathlib import Path
from typing import List

FIRST_ITEM_ID = 1_000_001  # matches itemId values used in the user review data


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_restaurant_paragraphs(text: str) -> List[str]:
    """Split the file into one paragraph per restaurant.

    Paragraphs are separated by blank lines. The leading dataset title
    (a Markdown heading such as ``### The Culinary Map of California``) is dropped.
    """
    paragraphs = [block.strip() for block in text.split("\n\n")]
    return [p for p in paragraphs if p and not p.startswith("#")]


def assign_item_id(index: int) -> int:
    return FIRST_ITEM_ID + index
