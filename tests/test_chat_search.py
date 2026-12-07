import numpy as np
import pytest

from culinary_kb.chat.search import cuisine_from, describe_filters, make_chat_search, max_price_from
from culinary_kb.indexing.vector_index import build_index
from culinary_kb.retrieval.retriever import Retriever


def same_vector_for_every_text(texts):
    # Every restaurant is equally similar to the query, so only the filters decide what comes back.
    return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))


def image_embed(paths):
    return np.tile(np.array([0.0, 1.0], dtype=np.float32), (len(paths), 1))


@pytest.fixture
def priced_index(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "recipe1.png").write_bytes(b"\x89PNG\r\n\x1a\n")  # the index needs at least one image
    recipes = [{"id": 1, "name": "Pizza", "cuisine": "Italian"}]
    restaurants = [
        {"name": "Saffron Cable", "food_style": "Modern Indian", "location": "Pasadena", "item_id": 1, "price_range": 1, "rating": 4.6},
        {"name": "The Saffron Cable", "food_style": "Modern Indian", "location": "Pasadena", "item_id": 2, "price_range": 1, "rating": 4.6},
        {"name": "The Copper Tandoor", "food_style": "Modern Indian", "location": "Venice", "item_id": 3, "price_range": 2, "rating": 4.2},
        {"name": "The Marigold Room", "food_style": "South Indian", "location": "Pasadena", "item_id": 4, "price_range": 2},
        {"name": "Luigi's", "food_style": "Italian", "location": "Pasadena", "item_id": 5, "price_range": 3, "rating": 4.8},
        {"name": "No Price Cafe", "food_style": "Indian Street Food", "location": "Venice", "item_id": 6},
    ]
    db = tmp_path / "chroma"
    build_index(restaurants, recipes, images, db, same_vector_for_every_text, image_embed)
    return db


def names(hits):
    return [h.metadata["name"] for h in hits]


def test_max_price_filter_keeps_restaurants_at_or_below_the_limit(priced_index):
    retriever = Retriever(priced_index, same_vector_for_every_text, image_embed)

    hits = retriever.search_restaurants("budget", k=10, max_price=1)

    assert set(names(hits)) == {"Saffron Cable", "The Saffron Cable"}


def test_cuisine_contains_matches_part_of_the_stored_cuisine_case_insensitively(priced_index):
    retriever = Retriever(priced_index, same_vector_for_every_text, image_embed)

    hits = retriever.search_restaurants("food", k=10, cuisine_contains="indian")

    assert "Luigi's" not in names(hits)
    assert "The Marigold Room" in names(hits)  # South Indian
    assert "No Price Cafe" in names(hits)  # Indian Street Food
    assert len(hits) == 5


def test_both_filters_together_and_k_limits_the_count(priced_index):
    retriever = Retriever(priced_index, same_vector_for_every_text, image_embed)

    hits = retriever.search_restaurants("food", k=2, cuisine_contains="Indian", max_price=2)

    assert len(hits) == 2
    assert all(h.metadata["price_range"] <= 2 for h in hits)


def test_restaurants_without_price_are_excluded_by_a_price_filter_only(priced_index):
    retriever = Retriever(priced_index, same_vector_for_every_text, image_embed)

    unpriced = retriever.search_restaurants("food", k=10, cuisine_contains="Street")
    priced_out = retriever.search_restaurants("food", k=10, max_price=4, cuisine_contains="Street")

    assert names(unpriced) == ["No Price Cafe"]
    assert priced_out == []


def test_max_price_from_maps_dollar_symbols_and_ignores_anything_else():
    assert max_price_from("$") == 1
    assert max_price_from(" $$ ") == 2
    assert max_price_from("$$$$") == 4
    assert max_price_from("cheap") is None
    assert max_price_from(None) is None


def test_cuisine_from_takes_the_first_named_cuisine():
    assert cuisine_from({"favorite_cuisines": ["  Indian ", "Thai"]}) == "Indian"
    assert cuisine_from({"favorite_cuisines": ["", None]}) is None
    assert cuisine_from({}) is None


def test_describe_filters_says_what_was_applied():
    assert describe_filters(None, None) == "any cuisine or price"
    assert describe_filters("Indian", 1) == "cuisine containing 'Indian' and price at most $"


def test_chat_search_reports_filters_and_lists_matches(priced_index, monkeypatch):
    # Use the test embedders instead of loading the real models.
    monkeypatch.setattr(
        "culinary_kb.chat.search.Retriever.from_defaults",
        classmethod(lambda cls, db: cls(db, same_vector_for_every_text, image_embed)),
    )
    search = make_chat_search(priced_index, k=10)

    text = search("budget indian dinner", {"favorite_cuisines": ["Indian"], "price_range": "$"})

    assert text.startswith("(Index results with cuisine containing 'Indian' and price at most $, best match first.)")
    assert "- Saffron Cable | cuisine: Modern Indian | location: Pasadena | $ | 4.6" in text
    assert "Marigold" not in text  # $$ is above the $ limit
    assert "Luigi's" not in text


def test_chat_search_says_when_nothing_matches(priced_index, monkeypatch):
    monkeypatch.setattr(
        "culinary_kb.chat.search.Retriever.from_defaults",
        classmethod(lambda cls, db: cls(db, same_vector_for_every_text, image_embed)),
    )
    search = make_chat_search(priced_index, k=10)

    text = search("thai", {"favorite_cuisines": ["Thai"]})

    assert text == "(The index has no restaurants with cuisine containing 'Thai'.)"
