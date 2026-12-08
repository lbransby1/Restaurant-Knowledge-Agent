"""The --ask-when-vague path: a request too open to recommend from gets questions, not a search.

With the flag off, the intent prompt and the routing are exactly as before.
"""

from culinary_kb.chat.bot import ASK_PROMPT, answer_message, handle_message
from culinary_kb.chat.intent import INTENT_PROMPT, INTENT_PROMPT_VAGUE, INTENTS, classify_intent

from test_chat import ScriptedLLM

INTENT = "intent classifier"
ASK = "help someone choose food"
QUESTIONS = "What cuisine are you in the mood for, and what budget?"


def recommend_that_must_not_run(message, preferences, intent, history):  # pragma: no cover
    raise AssertionError("the bot searched for recommendations when it should have asked questions")


def test_flag_off_prompt_is_unchanged():
    assert "vague" not in INTENT_PROMPT
    assert INTENT_PROMPT_VAGUE != INTENT_PROMPT


def test_flag_on_prompt_adds_the_vague_label_and_example():
    assert '- "vague"' in INTENT_PROMPT_VAGUE
    assert '"I want dinner ideas" -> vague' in INTENT_PROMPT_VAGUE
    assert '"I want dinner ideas" -> both' not in INTENT_PROMPT_VAGUE


def test_question_prompt_caps_the_number_of_questions():
    assert "Never ask more than three" in ASK_PROMPT
    assert "on its own line" in ASK_PROMPT


def test_vague_is_a_known_label():
    assert "vague" in INTENTS


def test_flag_off_never_returns_vague():
    llm = ScriptedLLM(replies={INTENT: "vague"})
    assert classify_intent("I want dinner ideas.", llm) == "clarification"


def test_flag_on_returns_vague_when_the_model_says_so():
    llm = ScriptedLLM(replies={INTENT: "vague"})
    assert classify_intent("I want dinner ideas.", llm, allow_vague=True) == "vague"
    system_msg, _ = llm.calls[0]
    assert system_msg == INTENT_PROMPT_VAGUE


def test_flag_on_asks_questions_without_searching_or_extracting_preferences():
    llm = ScriptedLLM(replies={INTENT: "vague", ASK: QUESTIONS, "preference extractor": '{"favorite_cuisines": ["Thai"]}'})
    answer = answer_message("I want dinner ideas.", llm, recommend_that_must_not_run, allow_vague=True)
    assert answer.intent == "vague"
    assert answer.reply == QUESTIONS
    # The question prompt was used, and no preference extraction ran.
    systems = [system for system, _ in llm.calls]
    assert ASK_PROMPT in systems
    assert not any("preference extractor" in system for system in systems)


def test_flag_on_passes_history_to_the_question_prompt():
    llm = ScriptedLLM(replies={INTENT: "vague", ASK: QUESTIONS})
    history = [("Where should I eat Thai food?", "Several Thai places suit that.")]
    answer_message("Something else?", llm, recommend_that_must_not_run, history=history, allow_vague=True)
    ask_calls = [user for system, user in llm.calls if ASK in system]
    assert ask_calls and "Conversation so far" in ask_calls[0]


def test_flag_off_vague_label_from_model_gets_the_help_reply():
    llm = ScriptedLLM(replies={INTENT: "vague"}, default="")
    reply = handle_message("I want dinner ideas.", llm, recommend_that_must_not_run, allow_vague=False)
    assert "food recommendation assistant" in reply


def test_specific_requests_still_get_recommendations_with_flag_on():
    seen = {}

    def recommend(message, preferences, intent, history):
        seen["intent"] = intent
        return "Here are the Thai options."

    llm = ScriptedLLM(replies={INTENT: "both", "preference extractor": "{}"})
    answer = answer_message("I feel like Thai food tonight.", llm, recommend, allow_vague=True)
    assert answer.intent == "both"
    assert seen["intent"] == "both"
