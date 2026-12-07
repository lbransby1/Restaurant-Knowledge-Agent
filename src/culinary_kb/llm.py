"""Claude client for text and image requests, built on the official Anthropic SDK."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from typing import Protocol

from .config import Settings

MAX_TOKENS = 4096  # enough for one restaurant's JSON or a short caption

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Usage:
    """Tokens billed for one request."""

    input_tokens: int
    output_tokens: int
    truncated: bool = False  # True when the reply hit MAX_TOKENS and was cut off


class ChatLLM(Protocol):
    """What the pipeline needs from a model: text in, text out, with optional images."""

    def chat(self, system_msg: str, user_msg: str) -> str: ...

    def chat_with_image(self, system_msg: str, user_msg: str, image_bytes: bytes) -> str: ...


def detect_media_type(data: bytes) -> str:
    """Return the image MIME type from its magic bytes. Claude accepts PNG, JPEG, GIF and WebP."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Unsupported image format (expected PNG, JPEG, GIF or WebP)")


class AnthropicChatLLM:
    """Calls Claude through the official Anthropic Python SDK.

    The SDK already retries 408/409/429/5xx and connection errors with backoff,
    so ``max_retries`` is passed straight through rather than re-implemented here.
    """

    def __init__(self, settings: Settings, model_id: str | None = None) -> None:
        import anthropic  # local import keeps the module importable without the SDK

        self._client = anthropic.Anthropic(api_key=settings.api_key, max_retries=settings.max_retries)
        self._model = model_id or settings.model_id
        self._effort = settings.effort

    def chat(self, system_msg: str, user_msg: str) -> str:
        return self._send(system_msg, [{"type": "text", "text": user_msg}])

    def chat_with_image(self, system_msg: str, user_msg: str, image_bytes: bytes) -> str:
        image_block = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": detect_media_type(image_bytes),
                "data": base64.standard_b64encode(image_bytes).decode("ascii"),
            },
        }
        return self._send(system_msg, [image_block, {"type": "text", "text": user_msg}])

    def chat_usage(self, system_msg: str, user_msg: str) -> tuple[str, Usage]:
        """Like ``chat``, but also returns the tokens the request used."""
        return self._send_with_usage(system_msg, [{"type": "text", "text": user_msg}])

    def _send(self, system_msg: str, content: list[dict]) -> str:
        return self._send_with_usage(system_msg, content)[0]

    def _send_with_usage(self, system_msg: str, content: list[dict]) -> tuple[str, Usage]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=MAX_TOKENS,
            system=system_msg,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self._effort},
        )
        if response.stop_reason == "refusal":
            category = response.stop_details.category if response.stop_details else None
            raise RuntimeError(f"Model refused the request (category: {category})")
        text = "".join(block.text for block in response.content if block.type == "text")
        truncated = response.stop_reason == "max_tokens"
        if truncated:
            logger.warning("Model reply was cut off at %d output tokens (model %s)", MAX_TOKENS, self._model)
        return text, Usage(response.usage.input_tokens, response.usage.output_tokens, truncated)


def build_llm(settings: Settings, model_id: str | None = None) -> ChatLLM:
    """Build the Claude client. ``model_id`` overrides ``settings.model_id`` for this client only."""
    return AnthropicChatLLM(settings, model_id)
