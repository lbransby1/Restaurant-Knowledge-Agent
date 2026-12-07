"""Chat interface for the recommendation system (module 3, lab 3). ``app`` imports Gradio, so it's loaded on demand."""

from .bot import handle_message, make_recommender
from .intent import INTENTS, classify_intent
from .preferences import extract_preferences

__all__ = ["INTENTS", "classify_intent", "extract_preferences", "handle_message", "make_recommender"]
