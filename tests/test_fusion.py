import numpy as np
import pytest

from culinary_kb.indexing.vector_index import build_index
from culinary_kb.retrieval.fusion import fuse_hits, format_fused, minmax, search_fused
from culinary_kb.retrieval.retriever import Hit, Retriever


def text_embed(texts):
    # Pasadena texts point along axis 0, everything else along axis 1.
    return np.array([[1.0, 0.0] if "Pasadena" in t else [0.0, 1.0] for t in texts], dtype=np.float32)


def clip_text_embed(texts):
    # Query text that mentions "pizza" points along axis 0, everything else along axis 1.
    return np.array([[1.0, 0.0] if "pizza" in t.lower() else [0.0, 1.0] for t in texts], dtype=np.float32)


def image_embed(paths):
    return np.array([[1.0, 0.0] if "recipe1." in str(p) else [0.0, 1.0] for p in paths], dtype=np.float32)


def hit(id_, distance, **meta):
    return Hit(id=id_, text=f"doc {id_}", metadata=meta, distance=distance)


def test_minmax_scales_to_unit_range_and_handles_equal_values():
    assert minmax([0.2, 0.6, 1.0]).tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert minmax([0.4, 0.4]).tolist() == [1.0, 1.0]
    assert minmax([]).size == 0


def test_text_only_weights_put_restaurants_first():
    articles = [hit("rest_1", 0.2, name="A"), hit("rest_2", 0.5, name="B")]
    images = [hit("img_1", 0.1, name="Pizza")]

    rows = fuse_hits(articles, images, w_text=1.0, w_img=0.0, top_n=None)

    assert [r.modality for r in rows[:2]] == ["article", "article"]
    assert rows[0].name == "A"


def test_image_only_weights_put_images_first():
    articles = [hit("rest_1", 0.2, name="A")]
    images = [hit("img_1", 0.1, name="Pizza"), hit("img_2", 0.3, name="Soup")]

    rows = fuse_hits(articles, images, w_text=0.0, w_img=1.0, top_n=None)

    assert rows[0].modality == "image" and rows[0].name == "Pizza"


def test_each_modality_reaches_the_top_when_weights_are_balanced():
    # Both modalities' best hits score 1.0 after normalisation, so a 50/50 split keeps one of each near the top.
    articles = [hit("rest_1", 0.2, name="A"), hit("rest_2", 0.9, name="B")]
    images = [hit("img_1", 0.1, name="Pizza"), hit("img_2", 0.9, name="Soup")]

    rows = fuse_hits(articles, images, w_text=0.5, w_img=0.5, top_n=2)

    assert {r.modality for r in rows} == {"article", "image"}


def test_top_n_limits_results_and_none_returns_everything():
    articles = [hit(f"rest_{i}", 0.1 * i, name=f"R{i}") for i in range(4)]
    assert len(fuse_hits(articles, [], top_n=2)) == 2
    assert len(fuse_hits(articles, [], top_n=None)) == 4


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError):
        fuse_hits([], [], w_text=-0.1, w_img=1.0)


def test_format_fused_says_when_nothing_matches():
    assert "No results" in format_fused([], title="t")


@pytest.fixture
def index_dir(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for recipe_id in (1, 2):
        (images / f"recipe{recipe_id}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    restaurants = [
        {"name": "Pasadena Pasta", "food_style": "Italian", "location": "Pasadena", "item_id": 1000001},
        {"name": "Sea Shack", "food_style": "Seafood", "location": "Venice", "item_id": 1000002},
    ]
    recipes = [{"id": 1, "name": "Pizza", "cuisine": "Italian"}, {"id": 2, "name": "Pad Thai", "cuisine": "Thai"}]
    db = tmp_path / "chroma"
    build_index(restaurants, recipes, images, db, text_embed, image_embed)
    return db


def test_search_fused_combines_both_collections(index_dir):
    retriever = Retriever(index_dir, text_embed, image_embed, clip_text_embed)

    rows = search_fused(retriever, "pizza", k_text=2, k_img=2, w_text=0.5, w_img=0.5, top_n=4)

    assert {r.modality for r in rows} == {"article", "image"}
    image_names = [r.name for r in rows if r.modality == "image"]
    assert "Pizza" in image_names


def test_search_fused_applies_location_filter_to_restaurants_only(index_dir):
    retriever = Retriever(index_dir, text_embed, image_embed, clip_text_embed)

    rows = search_fused(retriever, "pizza", k_text=2, k_img=2, location="Pasadena", top_n=None)

    assert [r.name for r in rows if r.modality == "article"] == ["Pasadena Pasta"]
    assert any(r.modality == "image" for r in rows)


def test_text_to_image_search_needs_the_clip_text_encoder(index_dir):
    retriever = Retriever(index_dir, text_embed, image_embed)
    with pytest.raises(RuntimeError):
        retriever.search_images_by_text("pizza")


def test_text_to_image_search_returns_matching_image(index_dir):
    retriever = Retriever(index_dir, text_embed, image_embed, clip_text_embed)
    hits = retriever.search_images_by_text("pizza", k=1)
    assert hits[0].metadata["name"] == "Pizza"
