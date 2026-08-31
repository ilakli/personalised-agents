from types import SimpleNamespace

import pytest

from personalised_agents.claude_batch import AnthropicBatchClient, extract_text
from personalised_agents.config import MissingSecretError


def test_extract_text_reads_first_text_block():
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="..."),
            SimpleNamespace(type="text", text="hello"),
        ]
    )
    assert extract_text(message) == "hello"


def test_extract_text_supports_dicts():
    message = {"content": [{"type": "text", "text": "hi"}]}
    assert extract_text(message) == "hi"


def test_extract_text_empty_content_is_empty_string():
    assert extract_text({"content": []}) == ""


def test_real_client_requires_the_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(MissingSecretError):
        AnthropicBatchClient()
