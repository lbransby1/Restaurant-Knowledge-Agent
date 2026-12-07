import json

import pytest

from culinary_kb.ingestion import captioning
from culinary_kb.ingestion.captioning import caption_recipes, caption_reviews, recipe_caption_prompt, review_caption_prompt


class FakeVisionLLM:
    """Records image calls and returns a canned caption. Can be told to fail for specific inputs."""

    def __init__(self, fail_on=None):
        self.calls = []
        self._fail_on = fail_on or set()

    def chat(self, system_msg, user_msg):  # pragma: no cover - not used by captioning
        raise AssertionError("captioning should only use chat_with_image")

    def chat_with_image(self, system_msg, user_msg, image_bytes):
        self.calls.append((system_msg, user_msg, image_bytes))
        if image_bytes in self._fail_on:
            raise RuntimeError("model unavailable")
        return f"  caption for {len(image_bytes)} bytes  "


def test_recipe_prompt_includes_dish_name():
    system, user = recipe_caption_prompt("Chicken Tikka Masala")
    assert "Chicken Tikka Masala" in user
    assert "Describe only what is visible" in system


def test_review_prompt_includes_review_text():
    _, user = review_caption_prompt("The lavender chicken was unique.")
    assert "The lavender chicken was unique." in user


def test_caption_recipes_adds_description_and_records_missing_image(tmp_path):
    recipes = [
        {"id": 1, "name": "Pizza", "cuisine": "Italian"},
        {"id": 2, "name": "Missing", "cuisine": "Thai"},
    ]
    recipes_path = tmp_path / "Recipes.json"
    recipes_path.write_text(json.dumps(recipes), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    (images / "recipe1.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 10)
    out = tmp_path / "out" / "augmented.json"

    report = caption_recipes(recipes_path, images, out, FakeVisionLLM())

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data[0]["image_description"].startswith("caption for")
    assert data[0]["image_description"] == data[0]["image_description"].strip()
    assert "image_description" not in data[1]
    assert report.succeeded == 1
    assert len(report.failed) == 1 and report.failed[0]["id"] == 2


def test_caption_recipes_continues_after_model_error(tmp_path):
    png = b"\x89PNG\r\n\x1a\n" + b"a" * 10
    recipes = [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}]
    (tmp_path / "Recipes.json").write_text(json.dumps(recipes), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    (images / "recipe1.png").write_bytes(png)
    (images / "recipe2.png").write_bytes(png)
    llm = FakeVisionLLM(fail_on={png})

    report = caption_recipes(tmp_path / "Recipes.json", images, tmp_path / "out.json", llm)

    assert report.succeeded == 0
    assert len(report.failed) == 2
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))[0].get("image_description") is None


def test_caption_reviews_parses_string_list_and_uses_review_text(tmp_path, monkeypatch):
    reviews = [
        {
            "reviewId": 1,
            "title": "Great greenhouse",
            "text": "Lovely plants.",
            "images": "['https://example.com/a.png','https://example.com/b.png']",
        },
        {"reviewId": 2, "title": "No photos", "text": "Fine.", "images": "[]"},
    ]
    (tmp_path / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")
    monkeypatch.setattr(captioning, "fetch_image", lambda url, **kw: b"\x89PNG\r\n\x1a\n" + url.encode())
    llm = FakeVisionLLM()

    report = caption_reviews(tmp_path / "reviews.json", tmp_path / "out.json", llm)

    data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(data[0]["image_captions"]) == 2
    assert data[1]["image_captions"] == []
    assert all("Lovely plants." in call[1] for call in llm.calls)
    assert report.succeeded == 2 and report.failed == []


def test_caption_reviews_records_download_failures(tmp_path, monkeypatch):
    reviews = [{"reviewId": 9, "title": "t", "text": "x", "images": ["https://example.com/bad.png"]}]
    (tmp_path / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")

    def broken(url, **kwargs):
        raise RuntimeError("404")

    monkeypatch.setattr(captioning, "fetch_image", broken)

    report = caption_reviews(tmp_path / "reviews.json", tmp_path / "out.json", FakeVisionLLM())

    data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert data[0]["image_captions"] == []
    assert report.failed[0]["url"] == "https://example.com/bad.png"
