"""Claude batches that survive an interruption: the batch id (and what each
request stands for) is saved in state.json before polling, so the next run
collects that batch instead of paying for it twice."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from personalised_agents.evaluate.store import load_state, save_state


class ResumableBatchClient(Protocol):
    def submit(self, requests: list[dict]) -> str: ...

    def wait(self, batch_id: str) -> dict[str, str]: ...


def pending_meta(state_path: str | Path, key: str) -> dict | None:
    pending = load_state(state_path).get("batches", {}).get(key)
    return None if pending is None else pending["meta"]


def run_batch(
    client: ResumableBatchClient,
    state_path: str | Path,
    key: str,
    requests: list[dict],
    meta: dict[str, dict],
    *,
    out: Callable[[str], None] = print,
) -> tuple[dict[str, str], dict[str, dict]]:
    state = load_state(state_path)
    pending = state.get("batches", {}).get(key)
    if pending is None:
        if not requests:
            return {}, {}
        batch_id = client.submit(requests)
        pending = {"id": batch_id, "meta": meta}
        state.setdefault("batches", {})[key] = pending
        save_state(state_path, state)
        out(f"Submitted Claude batch {batch_id} ({len(requests)} requests); waiting for it ...")
    else:
        out(f"Reattaching to Claude batch {pending['id']} from an interrupted run ...")
    return client.wait(pending["id"]), pending["meta"]


def clear_batch(state_path: str | Path, key: str) -> None:
    state = load_state(state_path)
    if state.get("batches", {}).pop(key, None) is not None:
        save_state(state_path, state)
