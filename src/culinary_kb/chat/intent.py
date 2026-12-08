"""Decide what a chat message is asking for (module 3, lab 3)."""

from __future__ import annotations

from ..llm import ChatLLM

INTENTS = ("restaurant", "recipe", "both", "clarification", "database", "vague")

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


VAGUE_LABEL_LINE = (
    '- "vague": the request is too open to recommend from, so the assistant should ask questions first '
    '(for example "I want dinner ideas" or "help me decide what to eat")\n'
)
VAGUE_EXAMPLES = (
    '"I want dinner ideas" -> vague\n"Help me decide what to eat" -> vague\n'
)

# The prompt the bot uses when asking questions is enabled. With the flag off, the prompt is exactly INTENT_PROMPT.
INTENT_PROMPT_VAGUE = INTENT_PROMPT.replace(
    '- "clarification"', VAGUE_LABEL_LINE + '- "clarification"', 1
).replace('"I want dinner ideas" -> both\n', VAGUE_EXAMPLES, 1)

ASK_LABEL = "vague"


def classify_intent(message: str, llm: ChatLLM, history: str = "", allow_vague: bool = False) -> str:
    """Return one of ``INTENTS``. Anything the model says that isn't a valid label becomes ``clarification``.

    ``history`` is the earlier conversation, if any, so that follow-up questions can be classified.
    With ``allow_vague`` the model may also answer ``vague`` (see ``INTENT_PROMPT_VAGUE``); otherwise it can't.
    """
    user_message = message if not history else f"Conversation so far:\n{history}\n\nLatest message: {message}"
    prompt = INTENT_PROMPT_VAGUE if allow_vague else INTENT_PROMPT
    valid = INTENTS if allow_vague else tuple(label for label in INTENTS if label != ASK_LABEL)
    reply = llm.chat(prompt, user_message).strip().lower().strip('."\'')
    return reply if reply in valid else "clarification"
