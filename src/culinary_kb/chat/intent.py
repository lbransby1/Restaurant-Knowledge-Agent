"""Decide what a chat message is asking for (module 3, lab 3)."""

from __future__ import annotations

from ..llm import ChatLLM

INTENTS = ("restaurant", "recipe", "both", "clarification", "database")

INTENT_PROMPT = """You are an intent classifier for a food recommendation system.

Classify the user's message as ONE of:
- "restaurant": the user wants restaurant recommendations
- "recipe": the user wants recipe recommendations
- "both": the user wants both restaurant and recipe recommendations
- "clarification": the user needs help, or is asking what the assistant can do
- "database": the user wants to add, edit or delete database entries

Examples:
"Where should I eat tonight?" -> restaurant
"How do I make lasagna?" -> recipe
"I want dinner ideas" -> both
"What can you help me with?" -> clarification
"I want to add a new restaurant" -> database
"I feel like Thai food tonight" -> both
"I'm in the mood for sushi" -> both
"Show me pasta recipes and where to eat pasta" -> both

Respond with ONLY the classification label."""


def classify_intent(message: str, llm: ChatLLM, history: str = "") -> str:
    """Return one of ``INTENTS``. Anything the model says that isn't a valid label becomes ``clarification``.

    ``history`` is the earlier conversation, if any, so that follow-up questions can be classified.
    """
    user_message = message if not history else f"Conversation so far:\n{history}\n\nLatest message: {message}"
    reply = llm.chat(INTENT_PROMPT, user_message).strip().lower().strip('."\'')
    return reply if reply in INTENTS else "clarification"
