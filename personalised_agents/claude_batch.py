"""One narrow seam to the Claude API: submit a batch, wait, return texts.

Everything else in the pipeline builds request dicts and parses text — pure
and contract-tested. Only AnthropicBatchClient touches the network, and no
test ever constructs it with a key present.
"""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from personalised_agents.config import require_env

# Every request disables extended thinking. Sonnet 5 / Opus 5 think by default
# on long prompts and the thinking counts against max_tokens, which truncated
# short, strictly formatted replies (see tests/test_claude_requests.py).
NO_THINKING = {"type": "disabled"}


def parse_json_reply(text: str) -> object:
    """A strict-JSON reply, tolerating code fences and prose before the object."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as error:
        found = _trailing_object(cleaned)
        if found is None:
            raise ValueError(f"not valid JSON: {error}") from error
        return found


def _trailing_object(text: str) -> dict | None:
    """The JSON object that ends a reply after some prose: a model sometimes
    reasons first and gives its answer last."""
    tail = text.rstrip().removesuffix("```").rstrip()
    decoder = json.JSONDecoder()
    start = tail.rfind("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(tail, start)
        except json.JSONDecodeError:
            pass
        else:
            if end == len(tail) and isinstance(value, dict):
                return value
        start = tail.rfind("{", 0, start)
    return None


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
