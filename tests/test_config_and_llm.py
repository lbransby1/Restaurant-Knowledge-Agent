import pytest

from culinary_kb.config import DEFAULT_MODEL, Settings
from culinary_kb.llm import AnthropicChatLLM, detect_media_type


@pytest.fixture
def clean_env(monkeypatch):
    for name in ("LLM_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_defaults_to_opus(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-test")
    settings = Settings.from_env(env_file=None)
    assert settings.model_id == DEFAULT_MODEL == "claude-opus-5-5"


def test_missing_key_is_reported(clean_env):
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        Settings.from_env(env_file=None)


def test_model_can_be_overridden(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-test")
    clean_env.setenv("LLM_MODEL", "claude-haiku-5-5")
    assert Settings.from_env(env_file=None).model_id == "claude-haiku-5-5"


def test_detect_media_type_by_magic_bytes():
    assert detect_media_type(b"\x89PNG\r\n\x1a\n rest") == "image/png"
    assert detect_media_type(b"\xff\xd8\xff\xe0 rest") == "image/jpeg"
    assert detect_media_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    with pytest.raises(ValueError):
        detect_media_type(b"not an image")


class _FakeBlock:
    def __init__(self, type_, text=""):
        self.type = type_
        self.text = text


class _FakeResponse:
    def __init__(self, blocks, stop_reason="end_turn"):
        self.content = blocks
        self.stop_reason = stop_reason
        self.stop_details = None
        self.usage = type("Usage", (), {"input_tokens": 12, "output_tokens": 3})()


class _FakeMessages:
    def __init__(self, response):
        self._response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self._response


class _FakeClient:
    def __init__(self, messages):
        self.messages = messages


def _llm_with(response):
    messages = _FakeMessages(response)
    llm = AnthropicChatLLM.__new__(AnthropicChatLLM)  # skip __init__ so no real client is built
    llm._client = _FakeClient(messages)
    llm._model = "claude-opus-5-5"
    llm._effort = "medium"
    return llm, messages


def test_text_request_shape_and_text_join():
    llm, messages = _llm_with(_FakeResponse([_FakeBlock("thinking"), _FakeBlock("text", "{"), _FakeBlock("text", "}")]))

    assert llm.chat("SYSTEM", "USER") == "{}"  # thinking blocks skipped, text joined
    assert messages.kwargs["system"] == "SYSTEM"
    assert messages.kwargs["messages"] == [{"role": "user", "content": [{"type": "text", "text": "USER"}]}]
    assert messages.kwargs["output_config"] == {"effort": "medium"}


def test_image_request_contains_base64_image_before_text():
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 8
    llm, messages = _llm_with(_FakeResponse([_FakeBlock("text", "a caption")]))

    assert llm.chat_with_image("S", "describe", png) == "a caption"
    content = messages.kwargs["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[0]["source"]["type"] == "base64"
    assert content[1] == {"type": "text", "text": "describe"}


def test_refusal_raises():
    llm, _ = _llm_with(_FakeResponse([], stop_reason="refusal"))
    with pytest.raises(RuntimeError, match="refused"):
        llm.chat("S", "U")
