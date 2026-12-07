"""Find recipes for a chat request and format them with their full ingredients and method.

The recipe collection (``augmented_food_recipe.json``) has 109 recipes, each with ingredients and numbered directions.
Every recipe is embedded once, when the chat starts, with the same text embedder as the restaurant index. A request
then returns the closest recipes, formatted so the report can copy the ingredients and steps as written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

EmbedFn = Callable[[list], np.ndarray]
DEFAULT_RECIPES = "data/processed/augmented_food_recipe.json"
NO_RECIPE_MATCH = "(No recipes in the collection matched this request.)"


def load_recipes(path: str | Path) -> List[Dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recipe_text(recipe: Dict[str, Any]) -> str:
    """The text that is embedded: the name, cuisine and ingredients. The method is left out so it doesn't dilute the match."""
    ingredients = ", ".join(recipe.get("ingredients", []))
    return f"{recipe.get('name', '')} ({recipe.get('cuisine', '')}). Ingredients: {ingredients}"


def format_recipe(recipe: Dict[str, Any]) -> str:
    """One recipe as text: its header, every ingredient, and every step in order."""
    lines = [f"### {recipe.get('name', 'Recipe')} ({recipe.get('cuisine', 'cuisine not given')})"]
    details = []
    for label, key in (("Serves", "servings"), ("Prep", "prep_time"), ("Cook", "cook_time")):
        if recipe.get(key):
            details.append(f"{label}: {recipe[key]}")
    if details:
        lines.append(" | ".join(details))
    lines.append("Ingredients:")
    lines.extend(f"- {item}" for item in recipe.get("ingredients", []))
    lines.append("Method:")
    lines.extend(f"{number}. {step}" for number, step in enumerate(recipe.get("directions", []), start=1))
    return "\n".join(lines)


class RecipeIndex:
    """Recipes, each with one normalised embedding. The embedder returns normalised vectors, so a dot product is cosine similarity."""

    def __init__(self, recipes: Sequence[Dict[str, Any]], embed: EmbedFn) -> None:
        self.recipes = list(recipes)
        self._embed = embed
        self._vectors = embed([recipe_text(r) for r in self.recipes]) if self.recipes else np.zeros((0, 0))

    @classmethod
    def from_file(cls, path: str | Path, embed: Optional[EmbedFn] = None) -> "RecipeIndex":
        """Load the recipes and embed them. The local text model is loaded when ``embed`` isn't given."""
        if embed is None:
            from ..indexing.vector_index import default_text_embedder

            embed = default_text_embedder()
        return cls(load_recipes(path), embed)

    def search(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """The ``k`` recipes closest to ``query``, best first."""
        if not self.recipes:
            return []
        query_vector = self._embed([query])[0]
        order = np.argsort(-(self._vectors @ query_vector))[:k]
        return [self.recipes[int(i)] for i in order]


def make_recipe_search(
    path: str | Path = DEFAULT_RECIPES, k: int = 3, embed: Optional[EmbedFn] = None
) -> Callable[[str], str]:
    """A search function for the chat: message -> the full text of the closest ``k`` recipes."""
    index = RecipeIndex.from_file(path, embed)

    def search(message: str) -> str:
        hits = index.search(message, k)
        if not hits:
            return NO_RECIPE_MATCH
        return "\n\n".join(format_recipe(recipe) for recipe in hits)

    return search
