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


class FakeBatches:
    def __init__(self, statuses=("in_progress", "ended")):
        self.statuses = list(statuses)
        self.created = []

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id="msgbatch_1")

    def retrieve(self, batch_id):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return SimpleNamespace(processing_status=status)

    def results(self, batch_id):
        def entry(custom_id, kind, text=None):
            message = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])
            return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type=kind, message=message))
        return [entry("a", "succeeded", "alpha"), entry("b", "errored")]


def fake_sdk(batches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


def test_submit_returns_the_batch_id():
    batches = FakeBatches()
    client = AnthropicBatchClient(poll_seconds=0, sdk=fake_sdk(batches))
    assert client.submit([{"custom_id": "a"}]) == "msgbatch_1"
    assert batches.created == [[{"custom_id": "a"}]]


def test_wait_polls_until_ended_and_keeps_only_successes():
    client = AnthropicBatchClient(poll_seconds=0, sdk=fake_sdk(FakeBatches()))
    assert client.wait("msgbatch_1") == {"a": "alpha"}


def test_run_with_no_requests_creates_nothing():
    batches = FakeBatches()
    client = AnthropicBatchClient(poll_seconds=0, sdk=fake_sdk(batches))
    assert client.run([]) == {}
    assert batches.created == []
