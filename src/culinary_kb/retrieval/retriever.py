"""Similarity retrieval with optional metadata filters over the vector index (module 2, lesson 2).

Each query is embedded with the same model that built its collection, so the query and the stored
vectors live in the same space. Results are ranked by cosine distance (smaller is more similar).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..indexing.vector_index import IMAGE_COLLECTION, TEXT_COLLECTION, default_clip, default_text_embedder

EmbedFn = Callable[[list], np.ndarray]


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    distance: float = 0.0


def build_where(**conditions: Any) -> Optional[dict]:
    """Turn keyword conditions into a Chroma ``where`` clause. Conditions set to None are ignored.

    ``build_where(location="Pasadena")`` -> ``{"location": "Pasadena"}``
    ``build_where(location="Pasadena", cuisine="Italian")`` -> ``{"$and": [...]}``
    ``build_where()`` -> None (no filter)
    """
    clauses = [{key: value} for key, value in conditions.items() if value is not None]
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _to_hits(res: dict) -> list[Hit]:
    # Chroma returns one list per query; we always send one query, so take the first.
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    return [
        Hit(id=i, text=docs[n] or "", metadata=metas[n] or {}, distance=float(dists[n]))
        for n, i in enumerate(ids)
    ]


class Retriever:
    """Top-k search over the restaurant and food-image collections."""

    def __init__(
        self,
        db_dir: str | Path,
        embed_text: EmbedFn,
        embed_image: EmbedFn,
        embed_clip_text: Optional[EmbedFn] = None,
    ) -> None:
        import chromadb

        client = chromadb.PersistentClient(path=str(db_dir))
        self._articles = client.get_collection(TEXT_COLLECTION)
        self._images = client.get_collection(IMAGE_COLLECTION)
        self._embed_text = embed_text
        self._embed_image = embed_image
        self._embed_clip_text = embed_clip_text

    @classmethod
    def from_defaults(cls, db_dir: str | Path) -> "Retriever":
        """Load the same local models that built the index. The first call downloads them."""
        embed_image, embed_clip_text = default_clip()
        return cls(db_dir, default_text_embedder(), embed_image, embed_clip_text)

    def search_restaurants(
        self,
        query: str,
        k: int = 5,
        location: Optional[str] = None,
        cuisine: Optional[str] = None,
        max_price: Optional[int] = None,
        cuisine_contains: Optional[str] = None,
    ) -> list[Hit]:
        """Top-k restaurants most similar to ``query``, limited by the given filters.

        - ``location``: exact match.
        - ``cuisine``: exact match on the stored food style (for example "Seafood").
        - ``cuisine_contains``: case-insensitive text match, so "Indian" finds "Modern Indian".
        - ``max_price``: keeps restaurants with ``price_range`` at or below this (1 = "$", 4 = "$$$$").

        Filters are applied before ranking, so the results are the best matches that pass every filter.
        Fewer than ``k`` results means fewer restaurants pass the filters.
        """
        total = self._articles.count()
        if total == 0:
            return []
        vector = self._embed_text([query])[0]
        # The text filter runs in Python after the query, so fetch extra candidates first.
        fetch = min(total, max(k * 10, 50) if cuisine_contains else k)
        price = None if max_price is None else {"$lte": int(max_price)}
        res = self._articles.query(
            query_embeddings=[vector.tolist()],
            n_results=fetch,
            where=build_where(location=location, cuisine=cuisine, price_range=price),
            include=["documents", "metadatas", "distances"],
        )
        hits = _to_hits(res)
        if cuisine_contains:
            needle = cuisine_contains.strip().lower()
            hits = [hit for hit in hits if needle in str(hit.metadata.get("cuisine", "")).lower()]
        return hits[:k]

    def search_images_by_text(self, query: str, k: int = 5, cuisine: Optional[str] = None) -> list[Hit]:
        """Top-k food images that match a text description, using CLIP's text encoder.

        Needs the CLIP text encoder, which ``from_defaults`` loads. Pass ``embed_clip_text`` to the constructor otherwise.
        """
        if self._embed_clip_text is None:
            raise RuntimeError("Text-to-image search needs an embed_clip_text function.")
        vector = self._embed_clip_text([query])[0]
        res = self._images.query(
            query_embeddings=[vector.tolist()],
            n_results=k,
            where=build_where(cuisine=cuisine),
            include=["documents", "metadatas", "distances"],
        )
        return _to_hits(res)

    def search_images_like(self, query_image_path: str | Path, k: int = 5, cuisine: Optional[str] = None) -> list[Hit]:
        """Top-k food images that look most like the image at ``query_image_path``."""
        vector = self._embed_image([str(query_image_path)])[0]
        res = self._images.query(
            query_embeddings=[vector.tolist()],
            n_results=k,
            where=build_where(cuisine=cuisine),
            include=["documents", "metadatas", "distances"],
        )
        return _to_hits(res)

    def image_path_for_recipe(self, recipe_id: int) -> Optional[str]:
        """Path of the stored image for ``recipe_id``, or None if it isn't in the index."""
        found = self._images.get(ids=[f"img_{recipe_id}"], include=["metadatas"])
        if not found["ids"]:
            return None
        return found["metadatas"][0]["image_path"]
