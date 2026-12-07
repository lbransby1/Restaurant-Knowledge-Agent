"""Data contracts for the structured restaurant knowledge base."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class Restaurant(BaseModel):
    """One restaurant, as extracted from its free-text description."""

    name: str
    location: str
    type: str
    food_style: str
    rating: Optional[float] = Field(default=None, ge=0, le=5)
    price_range: Optional[int] = Field(default=None, ge=1, le=4, description="Number of $ symbols")
    signatures: List[str] = Field(default_factory=list, description="Signature / hero dishes")
    vibe: Optional[str] = None
    environment: str
    shortcomings: List[str] = Field(default_factory=list)
    item_id: Optional[int] = Field(default=None, description="Joins to user review data; assigned by pipeline")
