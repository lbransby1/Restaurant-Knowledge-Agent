"""Routes a chat message to the right answer: help text, database pointer, or recommendations."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from ..agents import route_for_intent, run_recommendation_workflow
from ..llm import ChatLLM
from .intent import classify_intent
from .preferences import extract_preferences

logger = logging.getLogger(__name__)

# recommend(message, preferences, intent) -> the text to show the user
Recommender = Callable[[str, Dict[str, Any], str], str]

CLARIFICATION_REPLY = """I'm your food recommendation assistant. I can help you with:

- **Restaurant recommendations**: tell me your cuisine preferences, dietary restrictions and occasion.
- **Recipe recommendations**: tell me what you'd like to cook.
- **Database changes**: use the **Add Restaurant** tab to add a restaurant.

Describe what you're looking for and I'll suggest some options."""

DATABASE_REPLY = """To change the database, use the tabs above:

- **Add Restaurant**: submit a new restaurant. It's saved to the restaurant file, and you need to run `index` before it appears in search.
- **Add Recipe**: not supported yet.

Is there anything else I can help you with?"""

ERROR_REPLY = "Sorry, I couldn't process that request. Check that ANTHROPIC_API_KEY is set, then try again. ({error})"


@dataclass(frozen=True)
class Answer:
    """What the bot decided for one message: the intent it chose, and the reply it showed."""

    intent: str
    reply: str


def answer_message(message: str, llm: ChatLLM, recommend: Recommender) -> Answer:
    """Answer one chat message and report the intent that was chosen. Errors come back as a readable reply."""
    try:
        intent = classify_intent(message, llm)
        if intent == "clarification":
            return Answer(intent, CLARIFICATION_REPLY)
        if intent == "database":
            return Answer(intent, DATABASE_REPLY)
        preferences = extract_preferences(message, llm)
        return Answer(intent, recommend(message, preferences, intent))
    except Exception as exc:  # the chat window should show the problem, not crash
        logger.exception("Chat request failed")
        return Answer("error", ERROR_REPLY.format(error=exc))


def handle_message(message: str, llm: ChatLLM, recommend: Recommender) -> str:
    """Answer one chat message. Errors come back as a readable reply, not an exception."""
    return answer_message(message, llm, recommend).reply


def make_recommender(llm: ChatLLM, search: Optional[Callable[[str, Dict[str, Any]], str]] = None) -> Recommender:
    """Build the recommender that runs the six-agent workflow from the agents package.

    ``search`` (optional) finds candidates for this request, using the message and the extracted preferences.
    See ``chat.search.make_chat_search``. Without it, the agents work from the user's request alone.
    """

    def recommend(message: str, preferences: Dict[str, Any], intent: str) -> str:
        user_data = (
            f"Request type: {intent}\n"
            f"User message: {message}\n"
            f"Extracted preferences: {json.dumps(preferences, ensure_ascii=False)}"
        )
        retrieve = None
        if search is not None:
            # The workflow asks for candidates once it has a profile. The search uses the request, not the profile.
            retrieve = lambda _profile: search(message, preferences)  # noqa: E731
        result = run_recommendation_workflow(
            llm, user_data, retrieve=retrieve, route=route_for_intent(intent), preferences=preferences
        )
        return result.recommendations

    return recommend
