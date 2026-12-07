import json

import pytest

from culinary_kb.management import console as manage
from culinary_kb.management.console import manage_restaurants, next_item_id, show_restaurant_card

VALID_RESTAURANT = {
    "name": "The Copper Sprout",
    "location": "Asheville",
    "type": "Restaurant",
    "food_style": "Modern Appalachian",
    "rating": 4.5,
    "price_range": 2,
    "signatures": ["Cast-Iron Smoked Trout"],
    "vibe": "cozy",
    "environment": "reclaimed wood",
    "shortcomings": [],
}


class FakeLLM:
    def __init__(self, reply=None):
        self.reply = reply if reply is not None else json.dumps(VALID_RESTAURANT)
        self.calls = 0

    def chat(self, system_msg, user_msg):
        self.calls += 1
        return self.reply

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("manage does not use images")


@pytest.fixture
def scripted_input(monkeypatch):
    """Feed a fixed list of answers to input() and fail if the script runs out."""

    def install(answers):
        remaining = list(answers)

        def fake_input(prompt=""):
            if not remaining:
                raise AssertionError(f"input() called more times than scripted, prompt was: {prompt!r}")
            return remaining.pop(0)

        monkeypatch.setattr("builtins.input", fake_input)

    return install


def _db(tmp_path, records):
    path = tmp_path / "structured.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_add_then_delete_saves_and_keeps_backup(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [{"name": "Test Cafe", "location": "Test City"}])
    backup = tmp_path / "structured.json.bak"
    scripted_input(["3", "yes", "Copper Sprout", "Asheville", "4.5", "2", "A cafe description", "5", "yes", "1", "6"])

    manage_restaurants(path, backup, llm=FakeLLM())

    out = capsys.readouterr().out
    assert "✅ Restaurant added." in out
    assert "✅ Deleted Test Cafe." in out
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 1 and data[0]["name"] == "Copper Sprout"
    assert data[0]["item_id"] == 1000001
    assert backup.exists()


def test_delete_cancelled_leaves_data_unchanged(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [{"name": "Test Cafe", "location": "Test City"}])
    scripted_input(["5", "no", "6"])

    manage_restaurants(path, None)

    assert "Operation cancelled." in capsys.readouterr().out
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1


def test_browse_prints_na_for_missing_name(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [{"location": "Nowhere"}])
    scripted_input(["1", "6"])

    manage_restaurants(path, None)

    assert "1. N/A" in capsys.readouterr().out


def test_invalid_index_is_reported(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [{"name": "Test Cafe"}])
    scripted_input(["2", "9", "6"])

    manage_restaurants(path, None)

    assert "invalid index." in capsys.readouterr().out


def test_edit_updates_one_field_and_keeps_item_id(tmp_path, scripted_input, capsys):
    record = dict(VALID_RESTAURANT, item_id=1000007)
    path = _db(tmp_path, [record])
    editable = [k for k in record if k != "item_id"]
    answers = ["4", "yes", "1"] + ["quiet" if k == "vibe" else "" for k in editable] + ["6"]
    scripted_input(answers)

    manage_restaurants(path, None)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["vibe"] == "quiet"
    assert data[0]["item_id"] == 1000007
    assert "✅ Record updated." in capsys.readouterr().out


def test_edit_rejects_value_that_breaks_the_schema(tmp_path, scripted_input, capsys):
    record = dict(VALID_RESTAURANT, item_id=1000001)
    path = _db(tmp_path, [record])
    editable = [k for k in record if k != "item_id"]
    answers = ["4", "yes", "1"] + ["9" if k == "rating" else "" for k in editable] + ["6"]
    scripted_input(answers)

    manage_restaurants(path, None)

    assert json.loads(path.read_text(encoding="utf-8"))[0]["rating"] == 4.5
    assert "Update rejected" in capsys.readouterr().out


def test_add_with_unparseable_model_output_does_not_save(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [])
    scripted_input(["3", "yes", "Copper Sprout", "Asheville", "4.5", "2", "A description", "", "6"])  # blank reprompt cancels

    manage_restaurants(path, None, llm=FakeLLM(reply="not json at all"))

    assert "Could not process the description" in capsys.readouterr().out
    assert not path.exists() or json.loads(path.read_text(encoding="utf-8")) == []


def test_add_asks_name_then_location_then_description(tmp_path, monkeypatch):
    path = _db(tmp_path, [])
    answers = {
        "Are you sure? (type 'yes' to proceed):": "yes",
        "Restaurant name:": "Copper Sprout",
        "Location:": "Asheville",
        "Rating out of 5 (0-5):": "4.5",
        "Price range, 1 ($) to 4 ($$$$):": "2",
        "Description:": "A cafe.",
    }
    asked = []

    menu_replies = iter(["3", "6"])  # add once, then exit

    def fake_input(prompt=""):
        asked.append(prompt.strip())
        if prompt.strip() == "Action:":
            return next(menu_replies)
        return answers.get(prompt.strip(), "")

    monkeypatch.setattr("builtins.input", fake_input)
    manage_restaurants(path, None, llm=FakeLLM())

    prompts_in_order = [p for p in asked if p in answers]
    assert prompts_in_order == [
        "Are you sure? (type 'yes' to proceed):",
        "Restaurant name:",
        "Location:",
        "Rating out of 5 (0-5):",
        "Price range, 1 ($) to 4 ($$$$):",
        "Description:",
    ]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["name"] == "Copper Sprout"
    assert data[0]["location"] == "Asheville"


class SequenceLLM:
    """Returns the given replies in order, then keeps returning the last one."""

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, system_msg, user_msg):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def chat_with_image(self, system_msg, user_msg, image_bytes):  # pragma: no cover
        raise AssertionError("manage does not use images")


def _run_with_prompts(monkeypatch, path, menu_replies, answers, llm):
    asked = []
    menu = iter(menu_replies)

    def fake_input(prompt=""):
        key = prompt.strip()
        asked.append(key)
        if key == "Action:":
            return next(menu)
        return answers.get(key, "")

    monkeypatch.setattr("builtins.input", fake_input)
    manage_restaurants(path, None, llm=llm)
    return asked


def test_rating_and_price_prompts_reject_out_of_range_then_accept(monkeypatch, capsys):
    answers = iter(["abc", "7", "4.5"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    assert manage._ask_number("Rating: ", float, 0, 5) == 4.5
    assert "Enter a number from 0 to 5" in capsys.readouterr().out


def test_failed_add_reprompts_description_without_returning_to_menu(tmp_path, monkeypatch, capsys):
    path = _db(tmp_path, [])
    partial = dict(VALID_RESTAURANT, vibe=None, environment="")
    llm = SequenceLLM([json.dumps(partial), json.dumps(VALID_RESTAURANT)])
    answers = {
        "Are you sure? (type 'yes' to proceed):": "yes",
        "Restaurant name:": "Copper Sprout",
        "Location:": "Asheville",
        "Rating out of 5 (0-5):": "4.5",
        "Price range, 1 ($) to 4 ($$$$):": "2",
        "Description:": "A thin description.",
        "Description (Enter to cancel):": "A fuller description.",
    }

    asked = _run_with_prompts(monkeypatch, path, ["3", "6"], answers, llm)

    out = capsys.readouterr().out
    assert "could not fill: vibe, environment" in out
    assert asked.count("Action:") == 2  # menu shown before the add and after it, not in between
    assert asked[asked.index("Description:") + 1] == "Description (Enter to cancel):"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 1 and data[0]["name"] == "Copper Sprout" and data[0]["rating"] == 4.5


def test_blank_description_on_reprompt_cancels_back_to_menu(tmp_path, monkeypatch, capsys):
    path = _db(tmp_path, [])
    partial = dict(VALID_RESTAURANT, vibe=None)
    llm = SequenceLLM([json.dumps(partial)])
    answers = {
        "Are you sure? (type 'yes' to proceed):": "yes",
        "Restaurant name:": "Copper Sprout",
        "Location:": "Asheville",
        "Rating out of 5 (0-5):": "4.5",
        "Price range, 1 ($) to 4 ($$$$):": "2",
        "Description:": "A thin description.",
        "Description (Enter to cancel):": "",
    }

    _run_with_prompts(monkeypatch, path, ["3", "6"], answers, llm)

    assert "Operation cancelled." in capsys.readouterr().out
    assert not path.exists() or json.loads(path.read_text(encoding="utf-8")) == []


def test_add_refuses_record_with_missing_required_field(tmp_path, scripted_input, capsys):
    path = _db(tmp_path, [])
    partial = dict(VALID_RESTAURANT, vibe=None)
    scripted_input(["3", "yes", "Copper Sprout", "Asheville", "4.5", "2", "A cafe.", "", "6"])  # blank reprompt cancels

    manage_restaurants(path, None, llm=FakeLLM(reply=json.dumps(partial)))

    assert "could not fill: vibe" in capsys.readouterr().out
    assert not path.exists() or json.loads(path.read_text(encoding="utf-8")) == []


def test_lab_prompt_functions_return_system_and_user_messages():
    system, user = manage.restaurant_data_structure_prompt_generation("A taqueria in Santa Monica.")
    assert "A taqueria in Santa Monica." in user
    system, user = manage.JSON_auto_repair_prompts('{"name": 1}', "name must be a string")
    assert "name must be a string" in user


def test_new_data_entry_process_sets_item_id_from_argument():
    record = manage.new_data_entry_process("A kebab shop.", 1000042, llm=FakeLLM())
    assert record["item_id"] == 1000042
    assert record["name"] == "The Copper Sprout"


def test_next_item_id_is_unique_after_deletions():
    assert next_item_id([]) == 1000001
    assert next_item_id([{"item_id": 1000001}, {"item_id": 1000005}]) == 1000006


def test_show_restaurant_card_prints_all_fields(capsys):
    show_restaurant_card(dict(VALID_RESTAURANT, shortcomings=[]), 1)
    out = capsys.readouterr().out
    assert "[1] The Copper Sprout" in out
    assert "shortcomings: N/A" in out
