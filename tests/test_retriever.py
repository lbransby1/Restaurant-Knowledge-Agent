import numpy as np
import pytest

from culinary_kb.indexing.vector_index import build_index
from culinary_kb.retrieval.retriever import Retriever, _to_hits, build_where


def text_embed(texts):
    # Pasadena texts point along axis 0, everything else along axis 1.
    return np.array(
        [[1.0, 0.0] if "Pasadena" in t else [0.0, 1.0] for t in texts],
        dtype=np.float32,
    )


def query_embed_towards_other(texts):
    # A query that is closest to the non-Pasadena restaurants.
    return np.tile(np.array([0.0, 1.0], dtype=np.float32), (len(texts), 1))


def image_embed(paths):
    # recipe1 points along axis 0, every other image along axis 1.
    return np.array(
        [[1.0, 0.0] if "recipe1." in str(p) else [0.0, 1.0] for p in paths],
        dtype=np.float32,
    )


@pytest.fixture
def index_dir(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for recipe_id in (1, 2):
        (images / f"recipe{recipe_id}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    restaurants = [
        {"name": "Pasadena Pasta", "food_style": "Italian", "location": "Pasadena", "item_id": 1000001},
        {"name": "Sea Shack", "food_style": "Seafood", "location": "Venice", "item_id": 1000002},
        {"name": "Pasadena Tacos", "food_style": "Mexican", "location": "Pasadena", "item_id": 1000003},
    ]
    recipes = [{"id": 1, "name": "Pizza", "cuisine": "Italian"}, {"id": 2, "name": "Pad Thai", "cuisine": "Thai"}]
    db = tmp_path / "chroma"
    build_index(restaurants, recipes, images, db, text_embed, image_embed)
    return db


def test_build_where_combines_only_the_conditions_that_are_set():
    assert build_where() is None
    assert build_where(location=None, cuisine=None) is None
    assert build_where(location="Pasadena") == {"location": "Pasadena"}
    assert build_where(location="Pasadena", cuisine="Italian") == {
        "$and": [{"location": "Pasadena"}, {"cuisine": "Italian"}]
    }


def test_unfiltered_search_ranks_by_similarity(index_dir):
    retriever = Retriever(index_dir, query_embed_towards_other, image_embed)

    hits = retriever.search_restaurants("anything", k=3)

    assert hits[0].metadata["name"] == "Sea Shack"
    assert len(hits) == 3


def test_location_filter_keeps_only_matching_restaurants(index_dir):
    retriever = Retriever(index_dir, query_embed_towards_other, image_embed)

    hits = retriever.search_restaurants("anything", k=5, location="Pasadena")

    assert {h.metadata["name"] for h in hits} == {"Pasadena Pasta", "Pasadena Tacos"}
    assert all(h.metadata["location"] == "Pasadena" for h in hits)


def test_filter_with_no_match_returns_empty(index_dir):
    retriever = Retriever(index_dir, query_embed_towards_other, image_embed)
    assert retriever.search_restaurants("anything", k=5, location="Nowhere") == []


def test_image_search_returns_the_query_image_first(index_dir):
    retriever = Retriever(index_dir, query_embed_towards_other, image_embed)

    hits = retriever.search_images_like("recipe1.png", k=2)

    assert hits[0].id == "img_1"
    assert hits[0].metadata["name"] == "Pizza"


def test_image_path_lookup(index_dir):
    retriever = Retriever(index_dir, query_embed_towards_other, image_embed)
    assert retriever.image_path_for_recipe(2).endswith("recipe2.png")
    assert retriever.image_path_for_recipe(99) is None


def test_to_hits_unwraps_chroma_lists():
    res = {
        "ids": [["a", "b"]],
        "documents": [["doc a", None]],
        "metadatas": [[{"name": "A"}, None]],
        "distances": [[0.1, 0.4]],
    }
    hits = _to_hits(res)
    assert [h.id for h in hits] == ["a", "b"]
    assert hits[1].text == "" and hits[1].metadata == {} and hits[1].distance == pytest.approx(0.4)
