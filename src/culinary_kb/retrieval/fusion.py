"""Fuse restaurant and food-image results into one ranked list (module 2, lesson 3).

Each modality is searched on its own, with its own embedding model. The two sets of scores are then:

1. Converted from distance to similarity (``similarity = 1 - distance``).
2. Min-max normalised to [0, 1] within each modality, so each modality's best hit scores 1 and its worst scores 0.
3. Combined as ``fused = w_text * text_score + w_img * image_score``.

A hit from one modality has a score of 0 for the other, so it can still rank.

Caveat: min-max normalisation is relative to the candidates returned. The best candidate always scores 1, even if it
is a weak match. Large k values or very different score spreads change the result, so tune k and the weights together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .retriever import Hit, Retriever


@dataclass
class FusedHit:
    modality: str  # "article" or "image"
    id: str
    name: str
    text_score: float
    image_score: float
    fused: float
    snippet: str = ""
    metadata: dict = field(default_factory=dict)


def minmax(values) -> np.ndarray:
    """Scale values to [0, 1]. If all values are equal, return all ones (every hit is equally good)."""
    x = np.asarray(values, dtype=np.float32)
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def fuse_hits(
    article_hits: list[Hit],
    image_hits: list[Hit],
    w_text: float = 0.6,
    w_img: float = 0.4,
    top_n: Optional[int] = 5,
) -> list[FusedHit]:
    """Combine two result lists into one ranking. ``top_n=None`` returns every candidate."""
    if w_text < 0 or w_img < 0:
        raise ValueError("Fusion weights must not be negative.")

    text_norm = minmax([1.0 - h.distance for h in article_hits])
    image_norm = minmax([1.0 - h.distance for h in image_hits])

    rows: list[FusedHit] = []
    for hit, score in zip(article_hits, text_norm):
        rows.append(
            FusedHit(
                modality="article",
                id=hit.id,
                name=str(hit.metadata.get("name", hit.id)),
                text_score=float(score),
                image_score=0.0,
                fused=float(w_text * score),
                snippet=hit.text.replace("\n", " ").strip(),
                metadata=hit.metadata,
            )
        )
    for hit, score in zip(image_hits, image_norm):
        rows.append(
            FusedHit(
                modality="image",
                id=hit.id,
                name=str(hit.metadata.get("name", hit.id)),
                text_score=0.0,
                image_score=float(score),
                fused=float(w_img * score),
                snippet=hit.text.replace("\n", " ").strip(),
                metadata=hit.metadata,
            )
        )

    rows.sort(key=lambda r: r.fused, reverse=True)
    if top_n is None:
        return rows
    return rows[: max(0, int(top_n))]


def search_fused(
    retriever: Retriever,
    query: str,
    k_text: int = 5,
    k_img: int = 5,
    w_text: float = 0.6,
    w_img: float = 0.4,
    location: Optional[str] = None,
    cuisine: Optional[str] = None,
    top_n: Optional[int] = 5,
) -> list[FusedHit]:
    """Search restaurants by text and food images by CLIP text, then fuse the two lists."""
    articles = retriever.search_restaurants(query, k=k_text, location=location)
    images = retriever.search_images_by_text(query, k=k_img, cuisine=cuisine)
    return fuse_hits(articles, images, w_text=w_text, w_img=w_img, top_n=top_n)


def format_fused(rows: list[FusedHit], title: str = "", max_chars: int = 90) -> str:
    """Plain-text table of fused results, one hit per block."""
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    for index, row in enumerate(rows, start=1):
        snippet = row.snippet
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "..."
        lines.append(
            f"[{index}] {row.modality} | {row.name} | id={row.id} | fused={row.fused:.4f} "
            f"(text={row.text_score:.4f}, img={row.image_score:.4f})"
        )
        if snippet:
            lines.append(f"    {snippet}")
    if not rows:
        lines.append("No results. Try relaxing the filters.")
    return "\n".join(lines)
