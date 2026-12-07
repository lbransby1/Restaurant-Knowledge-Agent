import json

import numpy as np
import pytest

from culinary_kb.indexing import vector_index
from culinary_kb.indexing.vector_index import build_index, image_documents, restaurant_documents


def fake_text_embed(texts):
    # Deterministic, unit-length vectors so the tests never load a model.
    return np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))


def fake_image_embed(paths):
    return np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (len(paths), 1))


def _make_images(folder, ids):
    folder.mkdir(parents=True, exist_ok=True)
    for recipe_id in ids:
        (folder / f"recipe{recipe_id}.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def test_restaurant_documents_use_item_id_and_skip_nameless_records():
    records = [
        {"name": "Mar de Cortez", "food_style": "Baja seafood", "location": "Santa Monica", "item_id": 1000001},
        {"name": "", "item_id": 1000002},
        {"name": "No Id Cafe"},
    ]

    docs, skipped = restaurant_documents(records)

    assert [d["id"] for d in docs] == ["rest_1000001"]
    assert docs[0]["text"] == "Restaurant: Mar de Cortez\nCuisine: Baja seafood\nLocation: Santa Monica"
    assert skipped == 2


def test_image_documents_match_recipes_by_id_not_by_position(tmp_path):
    # Sorted file names are recipe1, recipe10, recipe2. Matching by position would mix these up.
    _make_images(tmp_path, [1, 2, 10])
    recipes = [
        {"id": 1, "name": "Pizza", "cuisine": "Italian"},
        {"id": 2, "name": "Pad Thai", "cuisine": "Thai"},
        {"id": 10, "name": "Tomato Soup", "cuisine": "Soup"},
    ]

    docs, unmatched = image_documents(tmp_path, recipes)

    by_id = {d["metadata"]["recipe_id"]: d["text"] for d in docs}
    assert by_id == {1: "Pizza", 2: "Pad Thai", 10: "Tomato Soup"}
    assert unmatched == []


def test_image_without_recipe_is_reported(tmp_path):
    _make_images(tmp_path, [1, 99])
    docs, unmatched = image_documents(tmp_path, [{"id": 1, "name": "Pizza"}])
    assert len(docs) == 1
    assert unmatched == ["recipe99.png"]


def test_build_index_writes_both_collections_and_is_rerunnable(tmp_path):
    images = tmp_path / "images"
    _make_images(images, [1, 2])
    restaurants = [{"name": "Mar de Cortez", "food_style": "Baja", "location": "Santa Monica", "item_id": 1000001}]
    recipes = [{"id": 1, "name": "Pizza", "cuisine": "Italian"}, {"id": 2, "name": "Pad Thai", "cuisine": "Thai"}]
    db = tmp_path / "chroma"

    report = build_index(restaurants, recipes, images, db, fake_text_embed, fake_image_embed)
    build_index(restaurants, recipes, images, db, fake_text_embed, fake_image_embed)  # second run resets the folder

    import chromadb

    client = chromadb.PersistentClient(path=str(db))
    articles = client.get_collection(vector_index.TEXT_COLLECTION)
    pictures = client.get_collection(vector_index.IMAGE_COLLECTION)
    assert articles.count() == 1
    assert pictures.count() == 2
    assert report.restaurants == 1 and report.images == 2
    found = pictures.get(ids=["img_2"])
    assert found["metadatas"][0]["name"] == "Pad Thai"


def test_run_index_prints_completion_message(tmp_path, capsys):
    images = tmp_path / "images"
    _make_images(images, [1])
    (tmp_path / "r.json").write_text(json.dumps([{"name": "A", "item_id": 1000001}]), encoding="utf-8")
    (tmp_path / "f.json").write_text(json.dumps([{"id": 1, "name": "Pizza"}]), encoding="utf-8")

    code = vector_index.run_index(
        str(tmp_path / "r.json"),
        str(tmp_path / "f.json"),
        str(images),
        str(tmp_path / "chroma"),
        embedders=(fake_text_embed, fake_image_embed),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "restaurant_articles" in out and "food_images" in out
    assert "Multimodal Vector Index Construction COMPLETE" in out
