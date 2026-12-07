"""Search the restaurant index with the user's own request and extracted preferences (module 3, lab 3)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from ..retrieval.retriever import Retriever

PRICE_SYMBOLS = {"$": 1, "$$": 2, "$$$": 3, "$$$$": 4}

Search = Callable[[str, Dict[str, Any]], str]


def max_price_from(price_range: Any) -> Optional[int]:
    """Turn a preference such as "$$" into the number the index stores (2). Anything else means no price limit."""
    if isinstance(price_range, str):
        return PRICE_SYMBOLS.get(price_range.strip())
    return None


def cuisine_from(preferences: Dict[str, Any]) -> Optional[str]:
    """The first cuisine the user named, or None."""
    cuisines = preferences.get("favorite_cuisines") or []
    for cuisine in cuisines:
        if isinstance(cuisine, str) and cuisine.strip():
            return cuisine.strip()
    return None


def describe_filters(cuisine: Optional[str], max_price: Optional[int]) -> str:
    parts = []
    if cuisine:
        parts.append(f"cuisine containing '{cuisine}'")
    if max_price is not None:
        parts.append(f"price at most {'$' * max_price}")
    return " and ".join(parts) or "any cuisine or price"


def make_chat_search(db: str, k: int = 20) -> Search:
    """Build the search used by the chat. The text of the request is the query. Cuisine and price are filters.

    The result is a text list the agents can read. It says which filters were applied, so a short list
    isn't mistaken for a bad search.
    """
    retriever = Retriever.from_defaults(db)

    def search(message: str, preferences: Dict[str, Any]) -> str:
        cuisine = cuisine_from(preferences)
        max_price = max_price_from(preferences.get("price_range"))
        hits = retriever.search_restaurants(message, k=k, cuisine_contains=cuisine, max_price=max_price)
        if not hits:
            return f"(The index has no restaurants with {describe_filters(cuisine, max_price)}.)"
        lines = []
        for hit in hits:
            meta = hit.metadata
            price = meta.get("price_range")
            price_text = "$" * price if isinstance(price, int) else "price unknown"
            rating = meta.get("rating")
            rating_text = f"{rating:.1f}" if isinstance(rating, float) else "rating unknown"
            lines.append(
                f"- {meta.get('name', hit.id)} | cuisine: {meta.get('cuisine', '')} | "
                f"location: {meta.get('location', '')} | {price_text} | {rating_text}"
            )
        header = f"(Index results with {describe_filters(cuisine, max_price)}, best match first.)"
        return header + "\n" + "\n".join(lines)

    return search
