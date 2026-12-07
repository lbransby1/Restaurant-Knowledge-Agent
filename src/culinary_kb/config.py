"""Runtime configuration, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class Settings:
    api_key: str
    model_id: str = DEFAULT_MODEL
    max_retries: int = 3
    max_repair_attempts: int = 2
    effort: str = "medium"  # low | medium | high | xhigh | max

    @classmethod
    def from_env(cls, env_file: Optional[str] = ".env") -> "Settings":
        """Build settings from the environment. Raises ``RuntimeError`` if ``ANTHROPIC_API_KEY`` is missing."""
        if env_file:
            load_dotenv(env_file, override=False)

        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("Missing required environment variable: ANTHROPIC_API_KEY")

        return cls(
            api_key=api_key,
            model_id=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
            max_repair_attempts=int(os.getenv("LLM_MAX_REPAIR_ATTEMPTS", "2")),
            effort=os.getenv("ANTHROPIC_EFFORT", "medium"),
        )
