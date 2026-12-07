"""Turn one restaurant paragraph into a validated ``Restaurant``, repairing bad LLM output if needed."""

from __future__ import annotations

import logging
import re

from ..llm import ChatLLM
from .prompts import build_extraction_prompt, build_repair_prompt
from ..schemas import Restaurant

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class ExtractionError(RuntimeError):
    """Raised when the LLM output could not be repaired into a valid ``Restaurant``."""


def _strip_code_fences(text: str) -> str:
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text.strip()


def extract_restaurant(paragraph: str, llm: ChatLLM, max_repair_attempts: int = 2) -> Restaurant:
    """Extract structured data from ``paragraph``.

    Flow: initial generation -> validate against the schema -> if invalid, ask the LLM
    to repair using the validation error, up to ``max_repair_attempts`` times.
    """
    system_msg, user_msg = build_extraction_prompt(paragraph)
    candidate = llm.chat(system_msg, user_msg)

    error = ""
    for attempt in range(max_repair_attempts + 1):
        try:
            return Restaurant.model_validate_json(_strip_code_fences(candidate))
        except ValueError as exc:  # pydantic.ValidationError and json errors are both ValueError
            error = str(exc)
            logger.info("Validation failed (attempt %d): %s", attempt + 1, error.splitlines()[0])

        if attempt < max_repair_attempts:
            repair_system, repair_user = build_repair_prompt(candidate, error)
            candidate = llm.chat(repair_system, repair_user)

    raise ExtractionError(f"Could not produce valid output after {max_repair_attempts} repair attempts: {error}")
