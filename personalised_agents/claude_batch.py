"""One narrow seam to the Claude API: submit a batch, wait, return texts.

Everything else in the pipeline builds request dicts and parses text — pure
and contract-tested. Only AnthropicBatchClient touches the network, and no
test ever constructs it with a key present.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

from personalised_agents.config import require_env


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_text(message: Any) -> str:
    for block in _get(message, "content", []) or []:
        if _get(block, "type") == "text":
            return _get(block, "text", "")
    return ""


class BatchClient(Protocol):
    def run(self, requests: list[dict]) -> dict[str, str]:
        """Submit message-creation requests; return custom_id -> text for
        the succeeded ones."""
        ...


class AnthropicBatchClient:
    def __init__(self, poll_seconds: int = 30, *, sdk: Any = None) -> None:
        if sdk is None:
            require_env("ANTHROPIC_API_KEY")
            import anthropic

            sdk = anthropic.Anthropic()
        self._client = sdk
        self._poll_seconds = poll_seconds

    def submit(self, requests: list[dict]) -> str:
        return self._client.messages.batches.create(requests=requests).id

    def wait(self, batch_id: str) -> dict[str, str]:
        while True:
            status = self._client.messages.batches.retrieve(batch_id)
            if status.processing_status == "ended":
                break
            time.sleep(self._poll_seconds)

        texts: dict[str, str] = {}
        for entry in self._client.messages.batches.results(batch_id):
            if entry.result.type == "succeeded":
                texts[entry.custom_id] = extract_text(entry.result.message)
        return texts

    def run(self, requests: list[dict]) -> dict[str, str]:
        if not requests:
            return {}
        return self.wait(self.submit(requests))
