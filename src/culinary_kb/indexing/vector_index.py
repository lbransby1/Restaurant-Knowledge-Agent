"""Build the multimodal vector index (course module 2, lesson 1).

Two Chroma collections are written to one folder:

- ``restaurant_articles``: one text document per restaurant, embedded with a sentence-transformer (384-d).
- ``food_images``: one image document per recipe image, embedded with CLIP (512-d).

Both sets of vectors are L2-normalised, so cosine similarity works directly.
The embedding models run locally, so building the index makes no API calls.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

TEXT_COLLECTION = "restaurant_articles"
IMAGE_COLLECTION = "food_images"
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

_RECIPE_FILE_RE = re.compile(r"^recipe(\d+)\.png$", re.IGNORECASE)

EmbedFn = Callable[[list], np.ndarray]


@dataclass
class IndexReport:
    restaurants: int = 0
    images: int = 0
    skipped_restaurants: int = 0
    unmatched_images: list[str] = field(default_factory=list)


def _restaurant_metadata(record: dict, name: str, item_id, cuisine: str, location: str) -> dict:
    """Metadata stored with each restaurant. Price and rating are numbers, so the retriever can filter on them."""
    metadata = {
        "source": "restaurant",
        "item_id": int(item_id),
        "name": name,
        "cuisine": cuisine,
        "location": location,
    }
    # Chroma can't store None, so leave the key out when the record has no value.
    if isinstance(record.get("price_range"), int):
        metadata["price_range"] = record["price_range"]
    if isinstance(record.get("rating"), (int, float)):
        metadata["rating"] = float(record["rating"])
    return metadata


def restaurant_documents(restaurants: list[dict]) -> tuple[list[dict], int]:
    """Return (documents, skipped_count). A restaurant is skipped if it has no name or no item_id."""
    docs: list[dict] = []
    skipped = 0
    for record in restaurants:
        name = str(record.get("name") or "").strip()
        item_id = record.get("item_id")
        if not name or item_id is None:
            skipped += 1
            continue
        cuisine = str(record.get("food_style") or "")
        location = str(record.get("location") or "")
        docs.append(
            {
                "id": f"rest_{item_id}",
                # Same text layout as the course lab, so the embeddings match its examples.
                "text": f"Restaurant: {name}\nCuisine: {cuisine}\nLocation: {location}",
                "metadata": _restaurant_metadata(record, name, item_id, cuisine, location),
            }
        )
    return docs, skipped


def image_documents(image_dir: Path, recipes: list[dict]) -> tuple[list[dict], list[str]]:
    """Pair each ``recipe<id>.png`` with its recipe by id. Return (documents, file names with no matching recipe).

    Matching by id is required. Pairing by position in a sorted file list would attach the wrong recipe
    to most images, because sorting puts recipe10.png before recipe2.png.
    """
    by_id = {int(r["id"]): r for r in recipes if r.get("id") is not None}
    docs: list[dict] = []
    unmatched: list[str] = []
    for path in sorted(Path(image_dir).glob("recipe*.png")):
        match = _RECIPE_FILE_RE.match(path.name)
        recipe = by_id.get(int(match.group(1))) if match else None
        if recipe is None:
            unmatched.append(path.name)
            continue
        recipe_id = int(recipe["id"])
        name = str(recipe.get("name") or f"recipe {recipe_id}")
        # Absolute, so the path still opens from any working folder (the notebook runs from notebooks/).
        absolute = str(path.resolve())
        docs.append(
            {
                "id": f"img_{recipe_id}",
                "text": name,  # readable in search results, as in the lab
                "image_path": absolute,
                "metadata": {
                    "source": "recipe_image",
                    "recipe_id": recipe_id,
                    "name": name,
                    "cuisine": str(recipe.get("cuisine") or ""),
                    "image_path": absolute,
                },
            }
        )
    return docs, unmatched


def _write_collection(client, name: str, ids: list[str], vectors: np.ndarray, texts: list[str], metadatas: list[dict]) -> None:
    if not ids:
        logger.warning("No documents for collection %s; it was not written.", name)
        return
    collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    collection.upsert(
        ids=ids,
        embeddings=np.asarray(vectors, dtype=np.float32).tolist(),
        documents=texts,
        metadatas=metadatas,
    )


def build_index(
    restaurants: list[dict],
    recipes: list[dict],
    image_dir: str | Path,
    db_dir: str | Path,
    embed_text: EmbedFn,
    embed_image: EmbedFn,
) -> IndexReport:
    """Rebuild both collections in ``db_dir`` from scratch and return a summary."""
    import chromadb

    text_docs, skipped = restaurant_documents(restaurants)
    image_docs, unmatched = image_documents(Path(image_dir), recipes)

    client = chromadb.PersistentClient(path=str(db_dir))
    # Drop both collections first, so reruns never keep stale vectors. Deleting the folder instead
    # fails on Windows while Chroma still has its files open.
    for name in (TEXT_COLLECTION, IMAGE_COLLECTION):
        try:
            client.delete_collection(name)
        except Exception:  # the collection does not exist yet
            pass

    text_vectors = embed_text([d["text"] for d in text_docs]) if text_docs else np.zeros((0, 384), np.float32)
    _write_collection(
        client,
        TEXT_COLLECTION,
        [d["id"] for d in text_docs],
        text_vectors,
        [d["text"] for d in text_docs],
        [d["metadata"] for d in text_docs],
    )

    image_vectors = embed_image([d["image_path"] for d in image_docs]) if image_docs else np.zeros((0, 512), np.float32)
    _write_collection(
        client,
        IMAGE_COLLECTION,
        [d["id"] for d in image_docs],
        image_vectors,
        [d["text"] for d in image_docs],
        [d["metadata"] for d in image_docs],
    )

    return IndexReport(
        restaurants=len(text_docs),
        images=len(image_docs),
        skipped_restaurants=skipped,
        unmatched_images=unmatched,
    )


def default_text_embedder() -> EmbedFn:
    """Load the sentence-transformer used for restaurant text (384-d). The first call downloads it."""
    from sentence_transformers import SentenceTransformer

    text_model = SentenceTransformer(TEXT_MODEL_NAME)

    def embed_text(texts: list) -> np.ndarray:
        return text_model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

    return embed_text


def default_clip() -> tuple[EmbedFn, EmbedFn]:
    """Load CLIP once and return (embed_image, embed_clip_text), both 512-d and normalised.

    ``embed_image`` embeds image files for the image index. ``embed_clip_text`` embeds query text in the
    same space, which is what makes text-to-image search possible.
    """
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).eval()
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    def _as_tensor(output):
        # Newer transformers returns a model output; the projected 512-d embedding is pooler_output.
        return output if isinstance(output, torch.Tensor) else output.pooler_output

    def _normalise(features):
        return features / features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def embed_image(paths: list) -> np.ndarray:
        vectors = []
        for start in range(0, len(paths), 16):
            images = []
            for path in paths[start : start + 16]:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
            inputs = clip_processor(images=images, return_tensors="pt")
            features = _normalise(_as_tensor(clip_model.get_image_features(**inputs)))
            vectors.append(features.cpu().numpy().astype(np.float32))
        return np.vstack(vectors)

    @torch.no_grad()
    def embed_clip_text(texts: list) -> np.ndarray:
        inputs = clip_processor(text=texts, return_tensors="pt", padding=True)
        features = _normalise(_as_tensor(clip_model.get_text_features(**inputs)))
        return features.cpu().numpy().astype(np.float32)

    return embed_image, embed_clip_text


def default_embedders() -> tuple[EmbedFn, EmbedFn]:
    """(text, image) embedders for building the index. Downloads the models on first use."""
    embed_image, _ = default_clip()
    return default_text_embedder(), embed_image


def run_index(
    restaurants_path: str,
    recipes_path: str,
    image_dir: str,
    db_dir: str,
    embedders: Optional[tuple[EmbedFn, EmbedFn]] = None,
) -> int:
    """CLI entry: load the JSON inputs, build the index, print a summary. Returns the process exit code."""
    restaurants = json.loads(Path(restaurants_path).read_text(encoding="utf-8"))
    recipes = json.loads(Path(recipes_path).read_text(encoding="utf-8"))
    embed_text, embed_image = embedders if embedders is not None else default_embedders()

    report = build_index(restaurants, recipes, image_dir, db_dir, embed_text, embed_image)

    print(f"✅ Article DB ready: {TEXT_COLLECTION} ({report.restaurants} restaurants)")
    print(f"✅ Image DB ready: {IMAGE_COLLECTION} ({report.images} images)")
    if report.skipped_restaurants:
        print(f"⚠️  Skipped {report.skipped_restaurants} restaurants with no name or item_id")
    if report.unmatched_images:
        print(f"⚠️  {len(report.unmatched_images)} image files had no matching recipe: {report.unmatched_images[:5]}")
    print("🎉 Multimodal Vector Index Construction COMPLETE")
    return 0
