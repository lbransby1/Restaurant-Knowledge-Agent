"""Routes a chat message to the right answer: help text, database pointer, or recommendations."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple

from ..agents import route_for_intent, run_recommendation_workflow
from ..llm import ChatLLM
from .intent import ASK_LABEL, classify_intent
from .preferences import extract_preferences

logger = logging.getLogger(__name__)

# recommend(message, preferences, intent, history) -> the text to show the user.
# ``history`` is the earlier conversation as text (empty for the first message).
Recommender = Callable[[str, Dict[str, Any], str, str], str]

HISTORY_TURNS = 4  # how many earlier exchanges the bot sees
HISTORY_CHARS = 600  # longest text kept from each earlier message

CLARIFICATION_REPLY = """Hi there! I'm your food recommendation assistant. I can help you with:

- **Restaurant recommendations**: tell me your cuisine preferences, dietary restrictions and occasion.
- **Recipe recommendations**: tell me what you'd like to cook, and I'll give you the ingredients and steps.
- **Database changes**: use the **Add Restaurant** tab to add a restaurant.

Describe what you're looking for and I'll suggest some options."""

DATABASE_REPLY = """To change the database, use the tabs above:

- **Add Restaurant**: submit a new restaurant. It's saved to the restaurant file, and you need to run `index` before it appears in search.
- **Add Recipe**: not supported yet.

Is there anything else I can help you with?"""

ASK_PROMPT = """You help someone choose food: restaurants and recipes. Their request is too vague to recommend from.

Ask one, two or three short, specific questions that would let you tailor the suggestions. Never ask more than three
questions in total. Put each question on its own line, with no numbering that splits a question into parts. Good topics
are cuisine, budget, area, dietary needs, how much time there is, and eating out versus cooking at home. Do not
suggest any restaurant or recipe yet. Keep the whole reply under 60 words, and reply with the questions only."""

ERROR_REPLY = "Sorry, I couldn't process that request. Check that ANTHROPIC_API_KEY is set, then try again. ({error})"


@dataclass(frozen=True)
class Answer:
    """What the bot decided for one message: the intent it chose, and the reply it showed."""

    intent: str
    reply: str


def normalize_history(history: Optional[Iterable[Any]]) -> list[tuple[str, str]]:
    """Earlier turns as (role, text) pairs. Accepts Gradio's [user, bot] pairs and {"role", "content"} dicts."""
    turns: list[tuple[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role, content = item.get("role", ""), item.get("content", "")
            text = content if isinstance(content, str) else str(content)
            if role in ("user", "assistant"):
                turns.append((role, text))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user, bot = item
            if user:
                turns.append(("user", str(user)))
            if bot:
                turns.append(("assistant", str(bot)))
    return turns


def format_history(history: Optional[Iterable[Any]], turns: int = HISTORY_TURNS, chars: int = HISTORY_CHARS) -> str:
    """The most recent exchanges as text, each message shortened. Empty when there is no earlier conversation."""
    pairs = normalize_history(history)
    recent = pairs[-2 * turns:]
    if not recent:
        return ""
    lines = []
    for role, text in recent:
        text = " ".join(text.split())
        if len(text) > chars:
            text = text[:chars].rstrip() + "..."
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


def answer_message(
    message: str,
    llm: ChatLLM,
    recommend: Recommender,
    history: Optional[Iterable[Any]] = None,
    allow_vague: bool = False,
) -> Answer:
    """Answer one chat message and report the intent that was chosen. Errors come back as a readable reply.

    With ``allow_vague`` (the ``--ask-when-vague`` flag), a request too open to recommend from gets questions first,
    and no restaurants or recipes are searched for it.
    """
    history_text = format_history(history)
    try:
        intent = classify_intent(message, llm, history_text, allow_vague=allow_vague)
        if intent == "clarification":
            return Answer(intent, CLARIFICATION_REPLY)
        if intent == "database":
            return Answer(intent, DATABASE_REPLY)
        if intent == ASK_LABEL:
            return Answer(intent, ask_questions(message, llm, history_text))
        preferences = extract_preferences(message, llm)
        return Answer(intent, recommend(message, preferences, intent, history_text))
    except Exception as exc:  # the chat window should show the problem, not crash
        logger.exception("Chat request failed")
        return Answer("error", ERROR_REPLY.format(error=exc))


def ask_questions(message: str, llm: ChatLLM, history: str = "") -> str:
    """The clarifying questions for a vague request. One model call, no restaurant or recipe search."""
    user_message = message if not history else f"Conversation so far:\n{history}\n\nLatest message: {message}"
    return llm.chat(ASK_PROMPT, user_message).strip()


def handle_message(
    message: str,
    llm: ChatLLM,
    recommend: Recommender,
    history: Optional[Iterable[Any]] = None,
    allow_vague: bool = False,
) -> str:
    """Answer one chat message. Errors come back as a readable reply, not an exception."""
    return answer_message(message, llm, recommend, history, allow_vague=allow_vague).reply


def last_assistant_reply(history: str) -> str:
    """The most recent assistant line in the formatted history, or an empty string."""
    for line in reversed(history.splitlines()):
        if line.startswith("Assistant: "):
            return line[len("Assistant: "):]
    return ""


def make_recommender(
    llm: ChatLLM,
    search: Optional[Callable[[str, Dict[str, Any]], str]] = None,
    recipe_search: Optional[Callable[[str], str]] = None,
    on_outputs: Optional[Callable[[Dict[str, str]], None]] = None,
) -> Recommender:
    """Build the recommender that runs the agents the router picks for the intent.

    ``search`` (optional) finds restaurant candidates for this request, using the message and the extracted preferences.
    See ``chat.search.make_chat_search``. ``recipe_search`` (optional) returns the full text of matching recipes.
    See ``chat.recipes.make_recipe_search``. Without these, the agents work from the user's request alone.
    """

    def recommend(message: str, preferences: Dict[str, Any], intent: str, history: str = "") -> str:
        user_data = (
            f"Request type: {intent}\n"
            f"User message: {message}\n"
            f"Extracted preferences: {json.dumps(preferences, ensure_ascii=False)}"
        )
        if history:
            user_data += f"\nConversation so far (oldest first):\n{history}"
        retrieve = None
        if search is not None:
            # The workflow asks for candidates once it has a profile. The search uses the request, not the profile.
            retrieve = lambda _profile: search(message, preferences)  # noqa: E731
        recipes = None
        if recipe_search is not None:
            # A follow-up such as "how do I make the first one?" names its dish only in the last reply, so search on both.
            query = f"{message} {last_assistant_reply(history)}".strip()
            recipes = lambda _profile: recipe_search(query)  # noqa: E731
        result = run_recommendation_workflow(
            llm,
            user_data,
            retrieve=retrieve,
            route=route_for_intent(intent),
            preferences=preferences,
            recipes=recipes,
        )
        if on_outputs is not None:
            on_outputs(dict(result.outputs))  # every agent's output, for debugging (the eval keeps them)
        return result.recommendations

    return recommend
