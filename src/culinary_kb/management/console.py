"""Interactive console for browsing and maintaining the structured restaurant database.

Writes go through the same schema and atomic writer that the lab 1 pipeline uses, so a
saved record always matches ``Restaurant`` and a crash never leaves a half-written file.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import ValidationError

from ..config import Settings
from ..ingestion.extraction import ExtractionError, extract_restaurant
from ..llm import ChatLLM, build_llm
from ..storage import write_json_atomic
from ..ingestion.prompts import build_extraction_prompt, build_repair_prompt
from ..schemas import Restaurant

BASE_ITEM_ID = 1000000
# Fields a new restaurant must have before it is saved. Lists (signatures, shortcomings) may be empty.
REQUIRED_FIELDS = ("type", "food_style", "vibe", "environment")
MENU = [
    "1. Browse All (Names)",
    "2. View Detailed Record",
    "3. Add New Restaurant",
    "4. Edit Restaurant Info",
    "5. Delete Restaurant",
    "6. Exit",
]


def load_data(file_path: str | Path) -> list[dict]:
    """Return the records in ``file_path``, or an empty list if the file does not exist yet."""
    path = Path(file_path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_data(file_path: str | Path, data: list[dict], backup_path: str | Path | None = None) -> None:
    """Save ``data`` atomically, copying the previous version to ``backup_path`` first."""
    path = Path(file_path)
    if backup_path is not None and path.exists():
        shutil.copyfile(path, backup_path)
    write_json_atomic(path, data)


def next_item_id(data: list[dict]) -> int:
    """One more than the largest existing item_id, so ids stay unique after deletions."""
    ids = [r["item_id"] for r in data if isinstance(r.get("item_id"), int)]
    return max(ids) + 1 if ids else BASE_ITEM_ID + 1


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, list):
        return "; ".join(str(v) for v in value) if value else "N/A"
    return str(value) if str(value) != "" else "N/A"


def show_restaurant_card(res: dict, index: int) -> None:
    """Print every field of one record. ``index`` is the 1-based number shown in the list."""
    print(f"\n[{index}] {_fmt(res.get('name'))}")
    for key, value in res.items():
        print(f"  {key}: {_fmt(value)}")


# --- Lab 3 functions -------------------------------------------------------
# Named as in the course exercise. Each one delegates to the lab 1 code, so the
# prompts, repair loop and schema live in one place.


def restaurant_data_structure_prompt_generation(restaurant_paragraph: str) -> tuple[str, str]:
    """Return (system_msg, user_msg) asking the model to structure one restaurant paragraph."""
    return build_extraction_prompt(restaurant_paragraph)


def JSON_auto_repair_prompts(response: str, error_message: str) -> tuple[str, str]:
    """Return (system_msg, user_msg) asking the model to fix invalid JSON using the validation error."""
    return build_repair_prompt(response, error_message)


class _ModelClient:
    """Lazily-built Claude client, so the lab-style functions work without passing an object around."""

    _llm: ChatLLM | None = None

    @classmethod
    def get(cls) -> ChatLLM:
        if cls._llm is None:
            cls._llm = build_llm(Settings.from_env())
        return cls._llm


def llm_model(system_msg: str, prompt_txt: str, params: dict | None = None) -> str:
    """Send one text request to Claude and return the reply. ``params`` is accepted for lab compatibility; model settings come from the environment."""
    return _ModelClient.get().chat(system_msg, prompt_txt)


class _ModelAdapter:
    """Presents ``llm_model`` through the ``ChatLLM`` interface that the extraction loop expects."""

    def chat(self, system_msg: str, user_msg: str) -> str:
        return llm_model(system_msg, user_msg)

    def chat_with_image(self, system_msg: str, user_msg: str, image_bytes: bytes) -> str:
        raise NotImplementedError("Restaurant entry is text-only")


def new_data_entry_process(
    paragraph: str,
    itemId: int,
    llm: ChatLLM | None = None,
    max_repair_attempts: int = 2,
) -> dict:
    """Structure one new restaurant paragraph and return a validated record with ``item_id`` set to ``itemId``.

    Uses ``llm`` if given, otherwise the Claude client from the environment.
    """
    client = llm if llm is not None else _ModelAdapter()
    restaurant = extract_restaurant(paragraph, client, max_repair_attempts)
    record = restaurant.model_dump()
    record["item_id"] = itemId
    return record


def _ask_number(prompt: str, cast: Callable[[str], Any], low: float, high: float) -> Optional[Any]:
    """Ask until the answer is a number from ``low`` to ``high``. A blank answer returns None (cancel)."""
    while True:
        raw = input(prompt).strip()
        if not raw:
            return None
        try:
            value = cast(raw)
        except ValueError:
            print(f"  Enter a number from {low:g} to {high:g}, or press Enter to cancel.")
            continue
        if low <= value <= high:
            return value
        print(f"  Enter a number from {low:g} to {high:g}, or press Enter to cancel.")


def _structure_entry(
    paragraph: str,
    typed: dict,
    item_id: int,
    llm: ChatLLM | None,
    max_repair_attempts: int,
) -> tuple[Optional[dict], Optional[str]]:
    """Structure one entry. Returns (record, None) on success or (None, reason) if it cannot be saved."""
    try:
        record = new_data_entry_process(paragraph, item_id, llm, max_repair_attempts)
    except ExtractionError as exc:
        return None, f"Could not process the description: {exc}"
    # Values typed by the user (name, location, rating, price) override anything the model guessed.
    record.update(typed)
    missing = [key for key in REQUIRED_FIELDS if record.get(key) in (None, "")]
    if missing:
        return None, f"The model could not fill: {', '.join(missing)}."
    return record, None


def _parse_index(raw: str, count: int) -> Optional[int]:
    """Return a 1-based index if ``raw`` names an existing record, otherwise None."""
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if 1 <= value <= count else None


def _parse_value(raw: str, current: Any) -> Any:
    """Convert typed text to the same type as the field's current value."""
    if isinstance(current, list):
        return [part.strip() for part in raw.split(";") if part.strip()]
    if isinstance(current, bool):
        return raw.lower() in ("y", "yes", "true")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def _edit_record(record: dict) -> bool:
    """Ask for a new value for each field. Enter keeps the current value. Returns True if anything changed."""
    changed = False
    for key in list(record.keys()):
        if key == "item_id":
            continue  # the item_id joins to review data and is never edited by hand
        raw = input(f"{key} [{_fmt(record[key])}] (Enter to keep): ").strip()
        if not raw:
            continue
        try:
            record[key] = _parse_value(raw, record[key])
            changed = True
        except ValueError:
            print(f"  Skipped {key}: '{raw}' is not a valid value.")
    return changed


def manage_restaurants(
    file_path: str | Path,
    backup_path: str | Path | None = None,
    llm: ChatLLM | None = None,
    max_repair_attempts: int = 2,
) -> None:
    """Run the menu until the user exits. ``llm`` is needed only for adding restaurants."""
    while True:
        data = load_data(file_path)
        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        for line in MENU:
            print(line)

        choice = input("\nAction: ").strip()

        if choice == "1":
            print("\n--- Current Listings ---")
            for index, record in enumerate(data, start=1):
                print(f"{index}. {_fmt(record.get('name'))}")

        elif choice == "2":
            index = _parse_index(input("Record number: "), len(data))
            if index is None:
                print("invalid index.")
            else:
                show_restaurant_card(data[index - 1], index)

        elif choice in ("3", "4", "5"):
            # Strict Security Warning
            print("\n❗ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = input("Are you sure? (type 'yes' to proceed): ").strip().lower()
            if confirm != "yes":
                print("Operation cancelled.")
                continue

            if choice == "3":
                name = input("Restaurant name: ").strip()
                location = input("Location: ").strip()
                if not (name and location):
                    print("Name and location are required. Operation cancelled.")
                    continue
                rating = _ask_number("Rating out of 5 (0-5): ", float, 0, 5)
                price_range = _ask_number("Price range, 1 ($) to 4 ($$$$): ", int, 1, 4)
                if rating is None or price_range is None:
                    print("Operation cancelled.")
                    continue
                description = input("Description: ").strip()
                if not description:
                    print("Description is required. Operation cancelled.")
                    continue
                typed = {"name": name, "location": location, "rating": rating, "price_range": price_range}
                # On a failed attempt, ask for the description again here. Enter with nothing typed cancels.
                while True:
                    record, problem = _structure_entry(
                        f"{name}, located in {location}. {description}",
                        typed,
                        next_item_id(data),
                        llm,
                        max_repair_attempts,
                    )
                    if record is not None:
                        data.append(record)
                        save_data(file_path, data, backup_path)
                        print("✅ Restaurant added.")
                        break
                    print(f"❌ Not saved. {problem} Try a fuller description.")
                    description = input("Description (Enter to cancel): ").strip()
                    if not description:
                        print("Operation cancelled.")
                        break

            elif choice == "4":
                index = _parse_index(input("Record number to edit: "), len(data))
                if index is None:
                    print("invalid index.")
                    continue
                candidate = dict(data[index - 1])
                if not _edit_record(candidate):
                    print("No changes made.")
                    continue
                try:
                    Restaurant.model_validate(candidate)
                except ValidationError as exc:
                    print(f"❌ Update rejected, the new values are not valid:\n{exc}")
                    continue
                data[index - 1] = candidate
                save_data(file_path, data, backup_path)
                print("✅ Record updated.")

            elif choice == "5":
                index = _parse_index(input("Record number to delete: "), len(data))
                if index is None:
                    print("invalid index.")
                    continue
                removed = data.pop(index - 1)
                save_data(file_path, data, backup_path)
                print(f"✅ Deleted {_fmt(removed.get('name'))}.")

        elif choice == "6":
            break
        else:
            print("Invalid input.")
