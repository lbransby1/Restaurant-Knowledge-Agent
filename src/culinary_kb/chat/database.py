"""Add a restaurant from the chat app's form, using the same validation as ``manage``."""

from __future__ import annotations

from pathlib import Path

from ..ingestion.extraction import ExtractionError
from ..llm import ChatLLM
from ..management.console import load_data, new_data_entry_process, next_item_id, save_data

PRICE_CHOICES = ("$", "$$", "$$$", "$$$$")


def add_restaurant_entry(
    name: str,
    cuisine: str,
    price: str,
    location: str,
    description: str,
    llm: ChatLLM,
    path: str | Path,
    max_repair_attempts: int = 2,
) -> str:
    """Structure the form fields with Claude and append the record to ``path``. Returns a status message.

    The description is combined with the other fields into one paragraph, which goes through the same
    extraction and schema check as the ``manage`` menu. Nothing is saved unless the record validates.
    The previous file is copied to ``<path>.bak`` first.
    """
    name, cuisine, location, description = (value.strip() for value in (name, cuisine, location, description))
    if not name or not location or not description:
        return "Please fill in the name, location and description."
    if price not in PRICE_CHOICES:
        return "Please choose a price range."

    paragraph = f"{name}, {location}. {cuisine or 'Restaurant'} restaurant. Price: {price}. {description}"
    records = load_data(path)
    item_id = next_item_id(records)
    try:
        record = new_data_entry_process(paragraph, item_id, llm=llm, max_repair_attempts=max_repair_attempts)
    except ExtractionError as exc:
        return f"Nothing was saved. The description couldn't be structured: {exc}"

    records.append(record)
    target = Path(path)
    save_data(target, records, backup_path=target.with_name(target.name + ".bak"))
    return f"Added {record['name']} as item {item_id}. Run `index` to make it searchable."


def add_recipe_entry(*_args, **_kwargs) -> str:
    """Recipes can't be added from the chat app yet. Their index needs image captions that this app doesn't create."""
    return "Adding recipes isn't supported yet. Recipes come from the lab 2 data."
