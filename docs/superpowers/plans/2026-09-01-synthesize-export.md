# Synthesize + Export (Plan 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `personalised-agents synthesize` (Claude-generated, corpus-grounded training candidates with a validation pass), `personalised-agents export` (reviewed candidates → `sft_dataset.jsonl` + `preferences.jsonl`), and the **examples mode** in the curate app — completing the corpus → reviewed-training-data path.

**Architecture:** Pure modules under `personalised_agents/synthesize/` build batch prompt requests from the corpus (pages minus a deterministic held-out slice minus page-vetoes), parse strict-JSON responses, and validate grounding (hard fails dropped and logged; soft flags mark candidates for human review). All API traffic reuses the existing `BatchClient` seam. A generic open-dataset slice (Dolly 15k) guards against forgetting. `personalised_agents/export/` joins candidates against the decisions store (explicit keeps/edits/rejects + auto-accepted unflagged candidates), re-validates edits, and emits the two final artifacts. The curate app gains an examples queue (flagged-first + a deterministic 5% audit sample of unflagged) and a review UI with keep/edit/reject-with-reason.

**Tech Stack:** Python 3.12 (`uv`), existing seams (`claude_batch.BatchClient`, `curate.store`), synthesis on `claude-sonnet-5` via the Message Batches API; TypeScript/Hono + React/Vite for the app additions; pytest + vitest.

**Spec:** `docs/superpowers/specs/2026-08-30-personalised-agents-design.md` (Stage 3 amended, Testing, Privacy) and `docs/superpowers/specs/2026-08-30-curation-tool-design.md` (examples mode, item identity, decisions store, export stage).

## Plan Series & Carried Obligations

Plan 4 of 5. Carried from plan 3's rulings:
- **Page vetoes take effect here:** pages with an effective `mode=pages, verdict=veto` decision are excluded from all grounding (the corpus keeps the files; synthesis never sees them).
- **Held-out set for stage 5:** a deterministic ~10% of corpus pages is reserved (`data/holdout.json`), excluded from all example generation, so plan 5's eval prompts come from records the model never trained on.
- The bulk "keep-all" variant of domains mode stays deferred (unrelated to this plan).

## Global Constraints

- Secrets from env only: `ANTHROPIC_API_KEY` via `require_env`, checked before any batch is built. Never in config/logs/disk.
- **No network and no API calls in any test.** The batch client is faked; the generic-dataset fetcher is injected; prompt construction and response parsing are contract-tested against literal strings.
- No personal data or real domains in committed code/tests/docs (`example.com`/`example.org`/`test.invalid` only). The Dolly dataset URL in config is a public dataset location, not a personal-data concern.
- Spec mix (configurable): interest 40% / recall 25% / curation 20% / absorption 15% of `total_examples`, PLUS ~10% of total as generic instruction data. Target total 2,000–4,000 (default 3,000).
- **The validator's contract (spec):** an example that references pages or facts absent from the corpus must not survive — the model must never be trained to hallucinate a fake history. Hard failures are dropped and logged to `data/synth_rejects.jsonl`; soft doubts become flags that route the candidate to human review.
- Example identity (curation spec, binding): `item_id = store.item_id({"type":"example","example_type":…,"messages":[…],"grounding":[sorted ids]})`. Verdicts for examples: `keep` | `edit` (payload carries the full edited message list) | `reject` (reason required: code from `hallucinated, generic, wrong-tone, bad-grounding, other`, optionally `code: free text`) | `undecided`.
- Export includes: explicit keeps + edits that re-pass validation + undecided candidates with `auto_accept` (no flags). Explicit rejects are excluded; edits and rejects feed `preferences.jsonl`. DPO training on preferences is NOT in scope (captured artifact only).
- `sft_dataset.jsonl` lines are `{"messages": [{"role": …, "content": …}, …]}` — the chat format Together's fine-tuning accepts.
- Decisions semantics unchanged: append-only, last-wins, both store implementations already locked by golden vectors.
- `data/` stays gitignored; synthetic fixtures only.

## File Structure

| File | Responsibility |
|------|----------------|
| `personalised_agents/config.py` (modify) | Add `SynthesizeConfig` |
| `personalised_agents/synthesize/__init__.py` | Package marker |
| `personalised_agents/synthesize/inputs.py` | Corpus bundle load, page-veto exclusion, deterministic holdout |
| `personalised_agents/synthesize/candidates.py` | Candidate record, identity, JSONL io |
| `personalised_agents/synthesize/validate.py` | Grounding validation: hard fails + soft flags |
| `personalised_agents/synthesize/prompts.py` | Batch request builders per type + strict-JSON response parsing |
| `personalised_agents/synthesize/generic.py` | Dolly slice: cached download (injected fetcher), deterministic sample |
| `personalised_agents/synthesize/cli.py` | `synthesize` subcommand |
| `personalised_agents/export/__init__.py`, `exporter.py`, `cli.py` | Join candidates × decisions → dataset + preferences; `export` subcommand |
| `personalised_agents/cli.py` (modify) | Register both subcommands |
| `web/server/queue.ts` (modify) | `examplesQueue` (flagged-first + 5% audit sample + reason tally) |
| `web/server/app.ts` (modify) | Examples-mode decision validation (edit payload, reject reason) |
| `web/src/keys.ts` | Shared guarded-keydown helper |
| `web/src/ExamplesMode.tsx` | Review UI: messages, flags, edit textarea, reject reasons |
| `web/src/App.tsx`, `DomainsMode.tsx`, `PagesMode.tsx`, `useReview.ts` (modify) | Per-mode key ownership; verdict options (payload/reason) |
| `config.yaml`, `README.md` (modify) | Knobs; stage docs + cost rows |
| `tests/test_*.py`, `web/test/*.test.ts(x)` | One test module per source module |

### Candidate record (on-disk, `data/sft_candidates.jsonl`, one JSON object per line)

```json
{"candidate_id": "<64 hex>", "example_type": "recall",
 "messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}],
 "grounding": ["<page_id>", "…"], "flags": ["short-answer"], "auto_accept": false}
```

`auto_accept = (flags == [])`. `grounding` is sorted; empty for `generic`. `candidate_id` is the curation-spec identity hash, so re-running synthesize carries decisions forward for byte-identical examples.

---

### Task 1: SynthesizeConfig

**Files:**
- Modify: `personalised_agents/config.py`, `config.yaml`
- Test: `tests/test_synthesize_config.py`

**Interfaces:**
- Consumes: existing `_build_section`, `Config`.
- Produces: `SynthesizeConfig` frozen dataclass — `total_examples: int = 3000`, `mix_interest: float = 0.40`, `mix_recall: float = 0.25`, `mix_curation: float = 0.20`, `mix_absorption: float = 0.15`, `generic_fraction: float = 0.10`, `holdout_fraction: float = 0.10`, `synthesis_model: str = "claude-sonnet-5"`, `page_char_limit: int = 3000`, `seed: int = 7`, `generic_url: str = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"`, `generic_cache_path: str = "data/cache/dolly.jsonl"`, `candidates_path: str = "data/sft_candidates.jsonl"`, `rejects_path: str = "data/synth_rejects.jsonl"`, `holdout_path: str = "data/holdout.json"`, `dataset_path: str = "data/sft_dataset.jsonl"`, `preferences_path: str = "data/preferences.jsonl"`. `Config` gains `synthesize: SynthesizeConfig`.

- [ ] **Step 1: Write the failing test**

`tests/test_synthesize_config.py`:

```python
from personalised_agents.config import load_config


def test_synthesize_defaults(tmp_path):
    s = load_config(tmp_path / "nope.yaml").synthesize
    assert s.total_examples == 3000
    assert (s.mix_interest, s.mix_recall, s.mix_curation, s.mix_absorption) == (
        0.40, 0.25, 0.20, 0.15,
    )
    assert s.generic_fraction == 0.10
    assert s.holdout_fraction == 0.10
    assert s.synthesis_model == "claude-sonnet-5"
    assert s.candidates_path == "data/sft_candidates.jsonl"
    assert s.dataset_path == "data/sft_dataset.jsonl"


def test_synthesize_overrides(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("synthesize:\n  total_examples: 100\n  seed: 1\n")
    s = load_config(path).synthesize
    assert s.total_examples == 100
    assert s.seed == 1
    assert s.mix_interest == 0.40
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synthesize_config.py -v`
Expected: FAIL — `AttributeError: 'Config' object has no attribute 'synthesize'`.

- [ ] **Step 3: Write the minimal implementation**

In `personalised_agents/config.py`, add after `EnrichConfig` (all defaults exactly as in the Interfaces block above):

```python
@dataclass(frozen=True)
class SynthesizeConfig:
    total_examples: int = 3000
    mix_interest: float = 0.40
    mix_recall: float = 0.25
    mix_curation: float = 0.20
    mix_absorption: float = 0.15
    generic_fraction: float = 0.10
    holdout_fraction: float = 0.10
    synthesis_model: str = "claude-sonnet-5"
    page_char_limit: int = 3000
    seed: int = 7
    generic_url: str = (
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k"
        "/resolve/main/databricks-dolly-15k.jsonl"
    )
    generic_cache_path: str = "data/cache/dolly.jsonl"
    candidates_path: str = "data/sft_candidates.jsonl"
    rejects_path: str = "data/synth_rejects.jsonl"
    holdout_path: str = "data/holdout.json"
    dataset_path: str = "data/sft_dataset.jsonl"
    preferences_path: str = "data/preferences.jsonl"


def _build_synthesize(section: dict[str, Any]) -> SynthesizeConfig:
    return _build_section(SynthesizeConfig, section)
```

Extend `Config` with `synthesize: SynthesizeConfig = field(default_factory=SynthesizeConfig)` and `load_config` with `synthesize=_build_synthesize(raw.get("synthesize") or {})`.

Append to `config.yaml`:

```yaml
synthesize:
  # Total corpus-grounded examples (2000-4000 sensible); generic adds ~10% on top.
  total_examples: 3000
  mix_interest: 0.40
  mix_recall: 0.25
  mix_curation: 0.20
  mix_absorption: 0.15
  generic_fraction: 0.10
  # Pages reserved for stage-5 evaluation; never used for training examples.
  holdout_fraction: 0.10
  synthesis_model: claude-sonnet-5
  page_char_limit: 3000
  seed: 7
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_synthesize_config.py tests/test_config.py tests/test_enrich_config.py -v`
Expected: PASS, all config tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/config.py config.yaml tests/test_synthesize_config.py
git commit -m "feat: synthesize configuration"
```

---

### Task 2: Corpus inputs, page-veto exclusion, holdout

**Files:**
- Create: `personalised_agents/synthesize/__init__.py`, `personalised_agents/synthesize/inputs.py`
- Test: `tests/test_synth_inputs.py`

**Interfaces:**
- Consumes: `enrich.fetch.PageRecord`/`load_pages`, `curate.store.Decision`/`item_id`/`load_effective_decisions`.
- Produces:
  - `page_item_id(url: str) -> str` — `item_id({"type": "page", "url": url})` (matches the TS queue's page identity).
  - `read_trails(path) -> list[dict]` — trails.jsonl lines; missing file → `[]`.
  - `CorpusBundle` frozen dataclass — `pages: tuple[PageRecord, ...]` (train pages only), `holdout_ids: tuple[str, ...]`, `profile: str`, `trails: tuple[dict, ...]`.
  - `is_holdout(page_id: str, fraction: float) -> bool` — deterministic: `int(page_id, 16) % max(round(1/fraction), 1) == 0`; `fraction <= 0` → always False.
  - `load_bundle(corpus_dir, decisions_path, *, holdout_fraction) -> CorpusBundle` — loads pages, drops pages whose `page_item_id(url)` has an effective `mode=pages, verdict=veto` decision, then splits out holdout ids.
  - `write_holdout(holdout_ids, path) -> None` — `{"page_ids": [...]}` JSON, parents created.

- [ ] **Step 1: Write the failing test**

`tests/test_synth_inputs.py`:

```python
import json

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.trails import Trail, write_trails
from personalised_agents.synthesize.inputs import (
    is_holdout,
    load_bundle,
    page_item_id,
    read_trails,
    write_holdout,
)


def page(url, score=100):
    return PageRecord(
        url=url, title="T", domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=score, summary="S",
    )


def make_corpus(tmp_path, urls):
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", ({"url": urls[0], "title": "T", "visited_at": "a"},))],
        corpus / "trails.jsonl",
    )
    return corpus


def test_holdout_is_deterministic_and_roughly_fractional():
    ids = [f"{i:016x}" for i in range(1000)]
    held = [i for i in ids if is_holdout(i, 0.1)]
    assert held == [i for i in ids if is_holdout(i, 0.1)]  # stable
    assert 50 <= len(held) <= 150  # ~10%
    assert not any(is_holdout(i, 0) for i in ids)


def test_bundle_excludes_holdout_pages(tmp_path):
    corpus = make_corpus(tmp_path, [f"https://docs.example.com/{i}" for i in range(50)])
    bundle = load_bundle(corpus, tmp_path / "decisions.jsonl", holdout_fraction=0.1)
    train_ids = {p.page_id for p in bundle.pages}
    assert set(bundle.holdout_ids).isdisjoint(train_ids)
    assert len(train_ids) + len(bundle.holdout_ids) == 50


def test_page_vetoes_are_excluded_from_everything(tmp_path):
    urls = [f"https://docs.example.com/{i}" for i in range(5)]
    corpus = make_corpus(tmp_path, urls)
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[0]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    assert urls[0] not in {p.url for p in bundle.pages}
    assert len(bundle.pages) == 4


def test_bundle_carries_profile_and_trails(tmp_path):
    corpus = make_corpus(tmp_path, ["https://docs.example.com/a"])
    bundle = load_bundle(corpus, tmp_path / "none.jsonl", holdout_fraction=0)
    assert bundle.profile.startswith("# Browsing profile")
    assert len(bundle.trails) == 1


def test_write_holdout_and_read_trails(tmp_path):
    write_holdout(("aa", "bb"), tmp_path / "nested" / "holdout.json")
    assert json.loads((tmp_path / "nested" / "holdout.json").read_text())["page_ids"] == ["aa", "bb"]
    assert read_trails(tmp_path / "absent.jsonl") == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synth_inputs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.synthesize'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/__init__.py`: empty.

`personalised_agents/synthesize/inputs.py`:

```python
"""What synthesis is allowed to see: corpus pages minus page-vetoes minus the
held-out slice reserved for stage-5 evaluation. The holdout is a pure
function of the page id, so re-runs reserve the same pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import item_id, load_effective_decisions
from personalised_agents.enrich.fetch import PageRecord, load_pages


def page_item_id(url: str) -> str:
    return item_id({"type": "page", "url": url})


def read_trails(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_holdout(page_id: str, fraction: float) -> bool:
    if fraction <= 0:
        return False
    return int(page_id, 16) % max(round(1 / fraction), 1) == 0


@dataclass(frozen=True)
class CorpusBundle:
    pages: tuple[PageRecord, ...]
    holdout_ids: tuple[str, ...]
    profile: str
    trails: tuple[dict, ...]


def load_bundle(
    corpus_dir: str | Path,
    decisions_path: str | Path,
    *,
    holdout_fraction: float,
) -> CorpusBundle:
    corpus_dir = Path(corpus_dir)
    decisions = load_effective_decisions(decisions_path)

    pages = []
    for page in load_pages(corpus_dir / "pages"):
        decision = decisions.get(page_item_id(page.url))
        if decision is not None and decision.mode == "pages" and decision.verdict == "veto":
            continue
        pages.append(page)

    holdout = tuple(p.page_id for p in pages if is_holdout(p.page_id, holdout_fraction))
    holdout_set = set(holdout)
    train = tuple(p for p in pages if p.page_id not in holdout_set)

    profile_path = corpus_dir / "profile.md"
    profile = profile_path.read_text(encoding="utf-8") if profile_path.exists() else ""
    return CorpusBundle(
        pages=train,
        holdout_ids=holdout,
        profile=profile,
        trails=tuple(read_trails(corpus_dir / "trails.jsonl")),
    )


def write_holdout(holdout_ids: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page_ids": list(holdout_ids)}, indent=2) + "\n", encoding="utf-8"
    )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_synth_inputs.py -v`
Expected: PASS, 5 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize tests/test_synth_inputs.py
git commit -m "feat: synthesis corpus bundle with veto exclusion and holdout"
```

---

### Task 3: Candidate records

**Files:**
- Create: `personalised_agents/synthesize/candidates.py`
- Test: `tests/test_candidates.py`

**Interfaces:**
- Consumes: `curate.store.item_id`.
- Produces:
  - `EXAMPLE_TYPES = ("interest", "recall", "curation", "absorption", "generic")`.
  - `identity_payload(example_type: str, messages: Sequence[dict], grounding: Sequence[str]) -> dict` — the curation-spec shape with `grounding` sorted.
  - `Candidate` frozen dataclass — `candidate_id: str`, `example_type: str`, `messages: tuple[dict, ...]`, `grounding: tuple[str, ...]`, `flags: tuple[str, ...]`, `auto_accept: bool`.
  - `make_candidate(example_type, messages, grounding, flags) -> Candidate` — sorts grounding, computes id, `auto_accept = not flags`.
  - `write_candidates(candidates, path) -> int`, `read_candidates(path) -> list[Candidate]` — JSONL, parents created, missing file → `[]`.

- [ ] **Step 1: Write the failing test**

`tests/test_candidates.py`:

```python
from personalised_agents.curate.store import item_id
from personalised_agents.synthesize.candidates import (
    Candidate,
    identity_payload,
    make_candidate,
    read_candidates,
    write_candidates,
)

MESSAGES = [
    {"role": "user", "content": "what did I read about widgets?"},
    {"role": "assistant", "content": "Two pages on docs.example.com."},
]


def test_identity_matches_curation_spec_shape():
    payload = identity_payload("recall", MESSAGES, ["bb", "aa"])
    assert payload == {
        "type": "example",
        "example_type": "recall",
        "messages": MESSAGES,
        "grounding": ["aa", "bb"],
    }


def test_candidate_id_is_the_store_hash_and_order_independent():
    a = make_candidate("recall", MESSAGES, ["bb", "aa"], [])
    b = make_candidate("recall", MESSAGES, ["aa", "bb"], ["short-answer"])
    assert a.candidate_id == item_id(identity_payload("recall", MESSAGES, ["aa", "bb"]))
    assert a.candidate_id == b.candidate_id  # flags are not identity


def test_auto_accept_iff_unflagged():
    assert make_candidate("recall", MESSAGES, ["aa"], []).auto_accept
    assert not make_candidate("recall", MESSAGES, ["aa"], ["short-answer"]).auto_accept


def test_jsonl_roundtrip(tmp_path):
    candidates = [
        make_candidate("recall", MESSAGES, ["aa"], []),
        make_candidate("generic", MESSAGES, [], ["short-answer"]),
    ]
    path = tmp_path / "nested" / "sft_candidates.jsonl"
    assert write_candidates(candidates, path) == 2
    assert read_candidates(path) == candidates
    assert read_candidates(tmp_path / "absent.jsonl") == []
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_candidates.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.synthesize.candidates'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/candidates.py`:

```python
"""Candidate training examples. Identity is content-addressed via the shared
decisions store, so re-running synthesize carries review verdicts forward for
byte-identical examples — the curation spec's core invariant."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import item_id

EXAMPLE_TYPES = ("interest", "recall", "curation", "absorption", "generic")


def identity_payload(
    example_type: str, messages: Sequence[dict], grounding: Sequence[str]
) -> dict:
    return {
        "type": "example",
        "example_type": example_type,
        "messages": [dict(m) for m in messages],
        "grounding": sorted(grounding),
    }


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    example_type: str
    messages: tuple[dict, ...]
    grounding: tuple[str, ...]
    flags: tuple[str, ...]
    auto_accept: bool


def make_candidate(
    example_type: str,
    messages: Sequence[dict],
    grounding: Sequence[str],
    flags: Sequence[str],
) -> Candidate:
    ordered = tuple(sorted(grounding))
    return Candidate(
        candidate_id=item_id(identity_payload(example_type, messages, ordered)),
        example_type=example_type,
        messages=tuple(dict(m) for m in messages),
        grounding=ordered,
        flags=tuple(flags),
        auto_accept=not flags,
    )


def write_candidates(candidates: Sequence[Candidate], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            payload = asdict(candidate)
            payload["messages"] = list(candidate.messages)
            payload["grounding"] = list(candidate.grounding)
            payload["flags"] = list(candidate.flags)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(candidates)


def read_candidates(path: str | Path) -> list[Candidate]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        out.append(
            Candidate(
                candidate_id=raw["candidate_id"],
                example_type=raw["example_type"],
                messages=tuple(raw["messages"]),
                grounding=tuple(raw["grounding"]),
                flags=tuple(raw["flags"]),
                auto_accept=raw["auto_accept"],
            )
        )
    return out
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_candidates.py -v`
Expected: PASS, 4 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/candidates.py tests/test_candidates.py
git commit -m "feat: content-addressed candidate records"
```

---

### Task 4: Grounding validator

**Files:**
- Create: `personalised_agents/synthesize/validate.py`
- Test: `tests/test_synth_validate.py`

**Interfaces:**
- Consumes: `enrich.fetch.PageRecord`.
- Produces:
  - `HARD = ("bad-shape", "unknown-grounding", "foreign-url", "no-grounding")`, `SOFT = ("no-title-overlap", "short-answer")`.
  - `validate_example(example_type: str, messages: Sequence[dict], grounding: Sequence[str], pages_by_id: dict[str, PageRecord]) -> tuple[list[str], list[str]]` → `(hard_fails, flags)`:
    - `bad-shape`: not ≥2 messages, roles not strictly alternating starting with `user` and ending with `assistant`, or any empty/missing content.
    - `no-grounding`: `example_type != "generic"` and grounding empty. (`generic` skips ALL other checks.)
    - `unknown-grounding`: any grounding id not in `pages_by_id`.
    - `foreign-url`: any `http(s)://…` URL appearing in any message that is not one of the grounding pages' URLs (extract with `re.findall(r"https?://[^\s)\"'<>]+", text)`, rstrip `.,;`).
    - `no-title-overlap` (soft, `recall`/`absorption` only): no 5+-char word from any grounding page's title appears case-insensitively in the assistant text.
    - `short-answer` (soft): final assistant content < 200 chars.

- [ ] **Step 1: Write the failing test**

`tests/test_synth_validate.py`:

```python
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.validate import validate_example


def page(url="https://docs.example.com/streaming-guide", title="Streaming Architecture Guide"):
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=60, summary="About streaming.",
    )


PAGES = {"aa": page()}
LONG = "The Streaming Architecture Guide you read covers backpressure. " * 5


def msgs(assistant, user="what did I read about streaming?"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def test_clean_example_passes():
    hard, flags = validate_example("recall", msgs(LONG), ["aa"], PAGES)
    assert hard == [] and flags == []


def test_unknown_grounding_is_hard():
    hard, _ = validate_example("recall", msgs(LONG), ["zz"], PAGES)
    assert "unknown-grounding" in hard


def test_foreign_url_is_hard():
    text = LONG + " see https://elsewhere.example.net/page"
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert "foreign-url" in hard


def test_grounded_url_is_fine():
    text = LONG + " see https://docs.example.com/streaming-guide."
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert hard == []


def test_missing_grounding_is_hard_except_generic():
    hard, _ = validate_example("recall", msgs(LONG), [], PAGES)
    assert "no-grounding" in hard
    hard, flags = validate_example("generic", msgs("Paris is the capital of France." * 10), [], PAGES)
    assert hard == [] and flags == []


def test_bad_shapes_are_hard():
    for bad in (
        [{"role": "assistant", "content": "x"}],
        [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}],
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "y"}],
        [{"role": "user", "content": "x"}],
    ):
        hard, _ = validate_example("recall", bad, ["aa"], PAGES)
        assert "bad-shape" in hard


def test_title_overlap_flag_for_recall_only():
    off_topic = "You read many interesting things last month, all of them great. " * 5
    _, flags = validate_example("recall", msgs(off_topic), ["aa"], PAGES)
    assert "no-title-overlap" in flags
    _, flags = validate_example("interest", msgs(off_topic), ["aa"], PAGES)
    assert "no-title-overlap" not in flags


def test_short_answer_flag():
    _, flags = validate_example("recall", msgs("Streaming Architecture Guide."), ["aa"], PAGES)
    assert "short-answer" in flags
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synth_validate.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/validate.py`:

```python
"""The grounding validator: the model must never be trained to hallucinate a
fake history. Hard failures are dropped from the candidate set entirely; soft
flags route the candidate to human review in the curate app."""

from __future__ import annotations

import re
from typing import Sequence

from personalised_agents.enrich.fetch import PageRecord

HARD = ("bad-shape", "unknown-grounding", "foreign-url", "no-grounding")
SOFT = ("no-title-overlap", "short-answer")

URL_PATTERN = re.compile(r"https?://[^\s)\"'<>]+")


def _shape_ok(messages: Sequence[dict]) -> bool:
    if len(messages) < 2:
        return False
    for index, message in enumerate(messages):
        expected = "user" if index % 2 == 0 else "assistant"
        if message.get("role") != expected or not str(message.get("content", "")).strip():
            return False
    return messages[-1]["role"] == "assistant"


def validate_example(
    example_type: str,
    messages: Sequence[dict],
    grounding: Sequence[str],
    pages_by_id: dict[str, PageRecord],
) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    flags: list[str] = []

    if not _shape_ok(messages):
        hard.append("bad-shape")
    if example_type == "generic":
        return hard, flags

    if not grounding:
        hard.append("no-grounding")
    unknown = [g for g in grounding if g not in pages_by_id]
    if unknown:
        hard.append("unknown-grounding")
    if hard:
        return hard, flags

    grounded_urls = {pages_by_id[g].url.rstrip("/") for g in grounding}
    all_text = " ".join(str(m.get("content", "")) for m in messages)
    for raw_url in URL_PATTERN.findall(all_text):
        if raw_url.rstrip(".,;").rstrip("/") not in grounded_urls:
            hard.append("foreign-url")
            break
    if hard:
        return hard, flags

    assistant_text = str(messages[-1].get("content", ""))
    if example_type in ("recall", "absorption"):
        title_words = {
            word.lower()
            for g in grounding
            for word in re.findall(r"[A-Za-z]{5,}", pages_by_id[g].title)
        }
        lowered = assistant_text.lower()
        if title_words and not any(word in lowered for word in title_words):
            flags.append("no-title-overlap")
    if len(assistant_text) < 200:
        flags.append("short-answer")
    return hard, flags
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_synth_validate.py -v`
Expected: PASS, 8 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/validate.py tests/test_synth_validate.py
git commit -m "feat: grounding validator with hard fails and review flags"
```

---

### Task 5: Prompt builders and response parsing

**Files:**
- Create: `personalised_agents/synthesize/prompts.py`
- Test: `tests/test_synth_prompts.py`

**Interfaces:**
- Consumes: `inputs.CorpusBundle`, `enrich.fetch.PageRecord`.
- Produces:
  - `mix_counts(total: int, config: SynthesizeConfig) -> dict[str, int]` — `{"interest": round(total*mix_interest), ...}` for the four grounded types.
  - `build_requests(bundle: CorpusBundle, counts: dict[str, int], *, model: str, page_char_limit: int, seed: int) -> tuple[list[dict], dict[str, tuple[str, ...]]]` — batch requests plus `grounding_map[custom_id] -> page_ids`. Deterministic (seeded `random.Random` for page selection). `custom_id = f"{example_type}-{index:05d}"`. Each request's params: `{"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": <prompt>}]}`. Grounding per type: interest → profile excerpt + 2 pages; recall → 1-2 pages (title, url, summary); curation → 3 pages + one trail's title sequence when available; absorption → 1 page with `text[:page_char_limit]`.
  - Every prompt instructs: reply with ONLY a JSON object `{"messages":[{"role":"user",...},{"role":"assistant",...}]}`; the assistant may reference only the supplied records; recall answers must cite the page by title.
  - `parse_example(text: str) -> list[dict]` — strips ``` fences, parses strict JSON, returns the `messages` list; raises `ValueError` on anything else.

- [ ] **Step 1: Write the failing test**

`tests/test_synth_prompts.py`:

```python
import json

import pytest

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle
from personalised_agents.synthesize.prompts import build_requests, mix_counts, parse_example


def page(i):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body " * 200, status="ok", fetched_at="2026-09-01T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=100 - i, summary=f"About guide {i}.",
    )


BUNDLE = CorpusBundle(
    pages=tuple(page(i) for i in range(10)),
    holdout_ids=(),
    profile="# Browsing profile\n\n## Interests\n- **Guides** — 10 pages\n",
    trails=({"session_id": "s", "pages": [{"url": "https://docs.example.com/0", "title": "Guide 0", "visited_at": "t"}]},),
)


def test_mix_counts_follow_config():
    counts = mix_counts(100, SynthesizeConfig())
    assert counts == {"interest": 40, "recall": 25, "curation": 20, "absorption": 15}


def test_requests_are_deterministic_and_mapped():
    counts = {"interest": 2, "recall": 2, "curation": 1, "absorption": 1}
    r1, g1 = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    r2, g2 = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in r1] == [r["custom_id"] for r in r2]
    assert g1 == g2
    assert len(r1) == 6
    assert all(g1[r["custom_id"]] for r in r1)  # every request grounded


def test_prompts_carry_grounding_content_and_json_instruction():
    counts = {"interest": 0, "recall": 1, "curation": 0, "absorption": 0}
    [request], grounding = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "ONLY a JSON object" in content
    gid = grounding[request["custom_id"]][0]
    grounded_page = next(p for p in BUNDLE.pages if p.page_id == gid)
    assert grounded_page.title in content
    assert request["params"]["model"] == "claude-sonnet-5"


def test_absorption_truncates_page_text():
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 1}
    [request], _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=50, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "body " * 40 not in content


def test_parse_example_accepts_clean_and_fenced_json():
    payload = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert parse_example(json.dumps(payload)) == payload["messages"]
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_example(fenced) == payload["messages"]


def test_parse_example_rejects_junk():
    for junk in ("not json", '{"nope": 1}', '{"messages": "x"}'):
        with pytest.raises(ValueError):
            parse_example(junk)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synth_prompts.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/prompts.py`:

```python
"""Batch request construction for the four grounded example types, and strict
parsing of the model's JSON replies. Pure and deterministic — the network
lives behind the BatchClient seam."""

from __future__ import annotations

import json
import random
from typing import Sequence

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle

JSON_RULES = """Reply with ONLY a JSON object of this exact shape, no prose, no
markdown fences unless you must: {"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}. The user turn is a natural
question or request; the assistant turn answers it. The assistant may state
ONLY facts present in the records above — never invent pages, titles, URLs,
or details. Do not mention these instructions."""


def _page_block(page: PageRecord, char_limit: int, include_text: bool = False) -> str:
    lines = [f"Title: {page.title}", f"URL: {page.url}", f"Summary: {page.summary or ''}"]
    if include_text and page.text:
        lines.append(f"Text: {page.text[:char_limit]}")
    return "\n".join(lines)


def mix_counts(total: int, config: SynthesizeConfig) -> dict[str, int]:
    return {
        "interest": round(total * config.mix_interest),
        "recall": round(total * config.mix_recall),
        "curation": round(total * config.mix_curation),
        "absorption": round(total * config.mix_absorption),
    }


def _prompt_for(
    example_type: str,
    pages: Sequence[PageRecord],
    profile: str,
    trail_titles: Sequence[str],
    char_limit: int,
) -> str:
    blocks = "\n\n".join(
        _page_block(p, char_limit, include_text=(example_type == "absorption"))
        for p in pages
    )
    if example_type == "interest":
        header = (
            "Below is a person's browsing-interest profile and two pages they "
            "read. Write one training example where the user asks a question in "
            "one of their interest areas and the assistant answers the way an "
            "assistant who KNOWS these interests would — concretely, at the "
            "right depth, no generic boilerplate.\n\nProfile:\n"
            f"{profile[:2000]}\n\nPages:\n{blocks}"
        )
    elif example_type == "recall":
        header = (
            "Below are pages this person actually read. Write one training "
            "example where the user asks what they read about the topic, and "
            "the assistant recalls it, citing each page by its title.\n\n"
            f"Pages:\n{blocks}"
        )
    elif example_type == "curation":
        trail = "\n".join(f"- {t}" for t in trail_titles) or "- (no trail available)"
        header = (
            "Below are pages this person read, plus one real browsing trail of "
            "theirs. Write one training example where the user asks for a "
            "recommendation or ranking in this area and the assistant recommends "
            "against these revealed preferences.\n\nPages:\n"
            f"{blocks}\n\nTrail:\n{trail}"
        )
    else:  # absorption
        header = (
            "Below is a page this person read, including its text. Write one "
            "training example where the user asks about this content and the "
            "assistant explains it accurately from the text alone.\n\nPage:\n"
            f"{blocks}"
        )
    return f"{header}\n\n{JSON_RULES}"


def build_requests(
    bundle: CorpusBundle,
    counts: dict[str, int],
    *,
    model: str,
    page_char_limit: int,
    seed: int,
) -> tuple[list[dict], dict[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    pages = list(bundle.pages)
    trail_title_lists = [
        [p["title"] for p in trail.get("pages", []) if p.get("title")]
        for trail in bundle.trails
    ]
    picks_per_type = {"interest": 2, "recall": 2, "curation": 3, "absorption": 1}

    requests: list[dict] = []
    grounding_map: dict[str, tuple[str, ...]] = {}
    for example_type in ("interest", "recall", "curation", "absorption"):
        for index in range(counts.get(example_type, 0)):
            k = min(picks_per_type[example_type], len(pages))
            chosen = rng.sample(pages, k) if k else []
            trail_titles = rng.choice(trail_title_lists) if (
                example_type == "curation" and trail_title_lists
            ) else []
            custom_id = f"{example_type}-{index:05d}"
            grounding_map[custom_id] = tuple(p.page_id for p in chosen)
            requests.append(
                {
                    "custom_id": custom_id,
                    "params": {
                        "model": model,
                        "max_tokens": 1024,
                        "messages": [
                            {
                                "role": "user",
                                "content": _prompt_for(
                                    example_type, chosen, bundle.profile,
                                    trail_titles, page_char_limit,
                                ),
                            }
                        ],
                    },
                }
            )
    return requests, grounding_map


def parse_example(text: str) -> list[dict]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("missing or malformed messages array")
    return messages
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_synth_prompts.py -v`
Expected: PASS, 6 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/prompts.py tests/test_synth_prompts.py
git commit -m "feat: grounded prompt builders and strict response parsing"
```

---

### Task 6: Generic instruction slice

**Files:**
- Create: `personalised_agents/synthesize/generic.py`
- Test: `tests/test_generic.py`

**Interfaces:**
- Consumes: nothing (fetcher injected).
- Produces:
  - `default_fetch_text(url: str) -> str` — `urllib.request` download (runtime only; NEVER called in tests).
  - `load_generic_examples(*, url, cache_path, count, seed, fetch_fn) -> list[list[dict]]` — returns `count` message-lists. Downloads via `fetch_fn(url)` to `cache_path` when the cache is missing (parents created); parses Dolly JSONL (`{"instruction", "context", "response"}` → user content = instruction (+ `\n\n` + context when non-empty), assistant = response); skips records with empty instruction/response; deterministic sample via `random.Random(seed).sample`; `count` capped at available records.

- [ ] **Step 1: Write the failing test**

`tests/test_generic.py`:

```python
import json

from personalised_agents.synthesize.generic import load_generic_examples

DOLLY = "\n".join(
    json.dumps(
        {"instruction": f"Question {i}?", "context": "ctx" if i % 2 else "", "response": f"Answer {i}."}
    )
    for i in range(20)
)


def test_downloads_once_then_uses_cache(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        return DOLLY

    cache = tmp_path / "cache" / "dolly.jsonl"
    first = load_generic_examples(
        url="https://data.example.org/d.jsonl", cache_path=cache, count=5, seed=7, fetch_fn=fetch
    )
    second = load_generic_examples(
        url="https://data.example.org/d.jsonl", cache_path=cache, count=5, seed=7, fetch_fn=fetch
    )
    assert calls == ["https://data.example.org/d.jsonl"]  # second run hit the cache
    assert first == second  # deterministic sample


def test_examples_are_chat_shaped(tmp_path):
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=3, seed=7, fetch_fn=lambda u: DOLLY
    )
    assert len(examples) == 3
    for messages in examples:
        assert messages[0]["role"] == "user" and messages[1]["role"] == "assistant"
        assert messages[0]["content"] and messages[1]["content"]


def test_context_is_appended_to_the_user_turn(tmp_path):
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=20, seed=7, fetch_fn=lambda u: DOLLY
    )
    with_ctx = [m for m in examples if "ctx" in m[0]["content"]]
    assert with_ctx and all("\n\nctx" in m[0]["content"] for m in with_ctx)


def test_count_capped_and_bad_rows_skipped(tmp_path):
    rows = DOLLY + "\n" + json.dumps({"instruction": "", "context": "", "response": "x"})
    examples = load_generic_examples(
        url="u", cache_path=tmp_path / "d.jsonl", count=999, seed=7, fetch_fn=lambda u: rows
    )
    assert len(examples) == 20
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_generic.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/generic.py`:

```python
"""~10% generic instruction data guards the fine-tune against catastrophic
forgetting. Source: databricks-dolly-15k (CC BY-SA 3.0), downloaded once at
runtime and cached under data/. Tests always inject fetch_fn."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable


def default_fetch_text(url: str) -> str:
    """Real network download. Never imported by tests."""
    from urllib.request import urlopen

    with urlopen(url, timeout=120) as response:  # noqa: S310 — https URL from config
        return response.read().decode("utf-8")


def load_generic_examples(
    *,
    url: str,
    cache_path: str | Path,
    count: int,
    seed: int,
    fetch_fn: Callable[[str], str],
) -> list[list[dict]]:
    cache_path = Path(cache_path)
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(fetch_fn(url), encoding="utf-8")

    rows = []
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        instruction = (raw.get("instruction") or "").strip()
        response = (raw.get("response") or "").strip()
        if not instruction or not response:
            continue
        context = (raw.get("context") or "").strip()
        user = f"{instruction}\n\n{context}" if context else instruction
        rows.append([
            {"role": "user", "content": user},
            {"role": "assistant", "content": response},
        ])

    sample_size = min(count, len(rows))
    return random.Random(seed).sample(rows, sample_size)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_generic.py -v`
Expected: PASS, 4 tests.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/generic.py tests/test_generic.py
git commit -m "feat: cached generic instruction slice from dolly"
```

---

### Task 7: The synthesize CLI

**Files:**
- Create: `personalised_agents/synthesize/cli.py`
- Modify: `personalised_agents/cli.py`
- Test: `tests/test_synthesize_cli.py`

**Interfaces:**
- Consumes: everything above; `claude_batch.AnthropicBatchClient`; `config.MissingSecretError`.
- Produces:
  - `add_parser(subparsers)` — `synthesize` with `--config` (default `config.yaml`), `--corpus-dir` (default `data/corpus`), `--decisions` (default `data/decisions.jsonl`), `--out`/`--rejects`/`--holdout` (defaults from `SynthesizeConfig`).
  - Seams: module-level `make_batch_client(config) -> AnthropicBatchClient` (constructed BEFORE building requests — fail fast on a missing key, clean stderr + exit 1) and `FETCH_GENERIC = default_fetch_text`.
  - `run(args) -> int` flow: load config → batch client (fail fast) → `load_bundle` (missing corpus → message + 1; empty train pages → message + 1) → `write_holdout` → `mix_counts(total_examples)` → `build_requests` → `client.run` → for each result: `parse_example` (ValueError → rejects log `{"custom_id", "error"}`) → `validate_example` with the request's grounding (hard fails → rejects log `{"custom_id", "hard": [...]}`; else `make_candidate`) → generic slice via `load_generic_examples(count=round(total*generic_fraction), fetch_fn=FETCH_GENERIC)` as `generic` candidates (empty grounding, no flags) → `write_candidates` → print summary (requested / returned / rejected / flagged / auto-accept counts, artifact paths) → 0.

- [ ] **Step 1: Write the failing test**

`tests/test_synthesize_cli.py`:

```python
import json

import pytest

import personalised_agents.synthesize.cli as synth_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.synthesize.candidates import read_candidates

GOOD = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the page titled Guide, at length. " * 8},
    ]
})

# Short answer: passes validation but earns the "short-answer" flag.
SHORT = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the Guide page."},
    ]
})

DOLLY = "\n".join(
    json.dumps({"instruction": f"Q{i}?", "context": "", "response": f"A{i}."})
    for i in range(30)
)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    for i in range(20):
        write_page(
            PageRecord(
                url=f"https://docs.example.com/{i}", title="Guide", domain="docs.example.com",
                text="body " * 100, status="ok", fetched_at="t", visit_count=1,
                total_dwell_seconds=60, score=100 - i, summary="About the guide.",
            ),
            corpus_dir / "pages",
        )
    (corpus_dir / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")

    class FakeBatch:
        def run(self, requests):
            # One junk reply (hard reject), one short reply (soft flag),
            # everything else a good example.
            out = {}
            for request in requests:
                cid = request["custom_id"]
                if cid == "recall-00000":
                    out[cid] = "not json at all"
                elif cid == "absorption-00000":
                    out[cid] = SHORT
                else:
                    out[cid] = GOOD
            return out

    monkeypatch.setattr(synth_cli, "make_batch_client", lambda config: FakeBatch())
    monkeypatch.setattr(synth_cli, "FETCH_GENERIC", lambda url: DOLLY)
    return corpus_dir


def args(tmp_path, corpus_dir, extra=()):
    config = tmp_path / "config.yaml"
    if not config.exists():
        config.write_text("synthesize:\n  total_examples: 20\n  holdout_fraction: 0.1\n")
    return [
        "synthesize", "--config", str(config),
        "--corpus-dir", str(corpus_dir),
        "--decisions", str(tmp_path / "decisions.jsonl"),
        "--out", str(tmp_path / "sft_candidates.jsonl"),
        "--rejects", str(tmp_path / "rejects.jsonl"),
        "--holdout", str(tmp_path / "holdout.json"),
        *extra,
    ]


def test_writes_candidates_holdout_and_rejects(tmp_path, corpus, capsys):
    code = main(args(tmp_path, corpus))
    assert code == 0
    candidates = read_candidates(tmp_path / "sft_candidates.jsonl")
    # 20 examples requested (8 interest, 5 recall, 4 curation, 3 absorption),
    # 1 junk reject (recall-00000), 1 flagged (absorption-00000, short),
    # +2 generic (10% of 20).
    types = {c.example_type for c in candidates}
    assert "generic" in types and "interest" in types
    assert len(candidates) == 21
    rejects = (tmp_path / "rejects.jsonl").read_text().splitlines()
    assert len(rejects) == 1 and "recall-00000" in rejects[0]
    holdout = json.loads((tmp_path / "holdout.json").read_text())
    assert isinstance(holdout["page_ids"], list)


def test_flags_route_to_review_not_rejects(tmp_path, corpus):
    main(args(tmp_path, corpus))
    candidates = read_candidates(tmp_path / "sft_candidates.jsonl")
    flagged = [c for c in candidates if c.flags]
    assert flagged and all(not c.auto_accept for c in flagged)


def test_missing_key_fails_fast(tmp_path, corpus, monkeypatch, capsys):
    def boom(config):
        raise MissingSecretError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(synth_cli, "make_batch_client", boom)
    assert main(args(tmp_path, corpus)) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_missing_corpus_errors(tmp_path, corpus, capsys):
    assert main(args(tmp_path, tmp_path / "nope")) == 1
    assert "corpus" in capsys.readouterr().err.lower()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_synthesize_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.synthesize.cli'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/synthesize/cli.py`:

```python
"""The `synthesize` subcommand: corpus → validated training candidates.
Requires ANTHROPIC_API_KEY (checked before any work); writes
sft_candidates.jsonl, synth_rejects.jsonl and holdout.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.synthesize.candidates import make_candidate, write_candidates
from personalised_agents.synthesize.generic import default_fetch_text, load_generic_examples
from personalised_agents.synthesize.inputs import load_bundle, write_holdout
from personalised_agents.synthesize.prompts import build_requests, mix_counts, parse_example
from personalised_agents.synthesize.validate import validate_example

FETCH_GENERIC = default_fetch_text


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.enrich.batch_poll_seconds)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "synthesize", help="Generate corpus-grounded training candidates with Claude"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--decisions", default="data/decisions.jsonl")
    parser.add_argument("--out", default=None)
    parser.add_argument("--rejects", default=None)
    parser.add_argument("--holdout", default=None)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    synth = config.synthesize
    out_path = Path(args.out or synth.candidates_path)
    rejects_path = Path(args.rejects or synth.rejects_path)
    holdout_path = Path(args.holdout or synth.holdout_path)

    try:
        client = make_batch_client(config)
    except MissingSecretError as error:
        print(str(error), file=sys.stderr)
        return 1

    corpus_dir = Path(args.corpus_dir)
    if not (corpus_dir / "pages").exists():
        print(f"No corpus at {corpus_dir}; run enrich --confirmed first.", file=sys.stderr)
        return 1
    bundle = load_bundle(corpus_dir, args.decisions, holdout_fraction=synth.holdout_fraction)
    if not bundle.pages:
        print("Corpus has no usable pages after vetoes/holdout.", file=sys.stderr)
        return 1
    write_holdout(bundle.holdout_ids, holdout_path)

    counts = mix_counts(synth.total_examples, synth)
    requests, grounding_map = build_requests(
        bundle, counts,
        model=synth.synthesis_model, page_char_limit=synth.page_char_limit, seed=synth.seed,
    )
    print(f"Submitting {len(requests)} generation requests...")
    results = client.run(requests)

    pages_by_id = {p.page_id: p for p in bundle.pages}
    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = []
    rejected = 0
    with rejects_path.open("w", encoding="utf-8") as rejects:
        for custom_id, text in results.items():
            example_type = custom_id.rsplit("-", 1)[0]
            grounding = list(grounding_map.get(custom_id, ()))
            try:
                messages = parse_example(text)
            except ValueError as error:
                rejects.write(json.dumps({"custom_id": custom_id, "error": str(error)}) + "\n")
                rejected += 1
                continue
            hard, flags = validate_example(example_type, messages, grounding, pages_by_id)
            if hard:
                rejects.write(json.dumps({"custom_id": custom_id, "hard": hard}) + "\n")
                rejected += 1
                continue
            candidates.append(make_candidate(example_type, messages, grounding, flags))

    generic_count = round(synth.total_examples * synth.generic_fraction)
    for messages in load_generic_examples(
        url=synth.generic_url, cache_path=synth.generic_cache_path,
        count=generic_count, seed=synth.seed, fetch_fn=FETCH_GENERIC,
    ):
        candidates.append(make_candidate("generic", messages, [], []))

    count = write_candidates(candidates, out_path)
    flagged = sum(1 for c in candidates if c.flags)
    auto = sum(1 for c in candidates if c.auto_accept)
    print(
        f"Candidates: {count} written ({auto} auto-accept, {flagged} flagged for "
        f"review); {rejected} rejected -> {rejects_path}"
    )
    print(f"Holdout: {len(bundle.holdout_ids)} pages reserved -> {holdout_path}")
    print(f"Review flagged candidates: personalised-agents curate (examples tab), then: export")
    return 0
```

In `personalised_agents/cli.py`, add `from personalised_agents.synthesize import cli as synthesize_cli` and `synthesize_cli.add_parser(subparsers)` after curate.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_synthesize_cli.py tests/test_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/synthesize/cli.py personalised_agents/cli.py tests/test_synthesize_cli.py
git commit -m "feat: synthesize CLI producing validated grounded candidates"
```

---

### Task 8: Export stage

**Files:**
- Create: `personalised_agents/export/__init__.py`, `personalised_agents/export/exporter.py`, `personalised_agents/export/cli.py`
- Modify: `personalised_agents/cli.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `candidates.Candidate/read_candidates`, `curate.store.Decision/load_effective_decisions`, `validate.validate_example`, `enrich.fetch.load_pages`.
- Produces:
  - `ExportResult` frozen dataclass — `dataset: tuple[tuple[dict, ...], ...]` (message-lists), `preferences: tuple[dict, ...]`, `counts: dict[str, int]` (keys: `explicit_keep`, `edited`, `auto_accepted`, `rejected`, `bounced_edits`, `needs_review`).
  - `select(candidates, decisions, pages_by_id) -> ExportResult` — per candidate, effective decision with `mode == "examples"`:
    - `keep` → original messages into dataset.
    - `edit` → payload `{"messages": [...]}` revalidated (`validate_example` with the candidate's type/grounding); hard fails → `bounced_edits` (excluded); clean → edited messages into dataset AND a preference `{"prompt": messages[:-1], "chosen": edited_last_assistant, "rejected": original_last_assistant}`.
    - `reject` → excluded; preference `{"prompt": messages[:-1], "chosen": None, "rejected": original_last_assistant, "reason": decision.reason}`.
    - no decision → dataset iff `candidate.auto_accept`, else `needs_review` (excluded).
  - `write_dataset(message_lists, path) -> int` — lines `{"messages": [...]}`; `write_preferences(preferences, path) -> int`.
  - `export/cli.py`: `add_parser` (`export` with `--config`, `--candidates`, `--decisions`, `--corpus-dir`, `--dataset`, `--preferences`, defaults from config) and `run` — reads inputs (missing candidates → message + 1), builds `pages_by_id` from the corpus, `select`, writes both artifacts, prints counts incl. a warning line when `needs_review > 0`. Registered in the top-level CLI.

- [ ] **Step 1: Write the failing test**

`tests/test_export.py`:

```python
import json

from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.export.exporter import select
from personalised_agents.synthesize.candidates import make_candidate

LONG = "You read the page titled Guide, and it covered many details. " * 6


def page(page_id_url="https://docs.example.com/a"):
    return PageRecord(
        url=page_id_url, title="Guide", domain="docs.example.com", text="body",
        status="ok", fetched_at="t", visit_count=1, total_dwell_seconds=60,
        score=60, summary="About the guide.",
    )


def msgs(answer=LONG):
    return [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": answer},
    ]


PAGE = page()
PAGES = {PAGE.page_id: PAGE}


def cand(flags=(), answer=LONG):
    return make_candidate("recall", msgs(answer), [PAGE.page_id], list(flags))


def decision(candidate, verdict, payload=None, reason=None):
    return Decision(
        item_id=candidate.candidate_id, mode="examples", verdict=verdict,
        ts="2026-09-01T00:00:00+00:00", payload=payload, reason=reason,
    )


def as_map(*decisions):
    return {d.item_id: d for d in decisions}


def test_explicit_keep_and_auto_accept_enter_the_dataset():
    kept = cand()
    auto = cand(answer=LONG + " More.")
    result = select([kept, auto], as_map(decision(kept, "keep")), PAGES)
    assert len(result.dataset) == 2
    assert result.counts["explicit_keep"] == 1
    assert result.counts["auto_accepted"] == 1


def test_flagged_undecided_needs_review_and_is_excluded():
    flagged = cand(flags=["short-answer"])
    result = select([flagged], {}, PAGES)
    assert result.dataset == ()
    assert result.counts["needs_review"] == 1


def test_reject_is_excluded_and_captured_as_preference():
    c = cand()
    result = select([c], as_map(decision(c, "reject", reason="generic: too bland")), PAGES)
    assert result.dataset == ()
    [pref] = result.preferences
    assert pref["chosen"] is None
    assert pref["rejected"] == LONG
    assert pref["reason"].startswith("generic")


def test_valid_edit_replaces_and_creates_preference():
    c = cand()
    edited = msgs(LONG + " Edited by hand for accuracy.")
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    [messages] = result.dataset
    assert messages[-1]["content"].endswith("Edited by hand for accuracy.")
    [pref] = result.preferences
    assert pref["chosen"].endswith("Edited by hand for accuracy.")
    assert pref["rejected"] == LONG


def test_edit_that_fails_validation_bounces():
    c = cand()
    bad = msgs("See https://elsewhere.example.net/x for details. " * 5)
    result = select([c], as_map(decision(c, "edit", payload={"messages": bad})), PAGES)
    assert result.dataset == ()
    assert result.counts["bounced_edits"] == 1


def test_export_cli_writes_together_format(tmp_path, capsys):
    from personalised_agents.synthesize.candidates import write_candidates

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "keep"))
    config = tmp_path / "config.yaml"
    config.write_text("synthesize: {}\n")

    code = main([
        "export", "--config", str(config),
        "--candidates", str(tmp_path / "cands.jsonl"),
        "--decisions", str(decisions),
        "--corpus-dir", str(corpus),
        "--dataset", str(tmp_path / "sft_dataset.jsonl"),
        "--preferences", str(tmp_path / "preferences.jsonl"),
    ])
    assert code == 0
    [line] = (tmp_path / "sft_dataset.jsonl").read_text().splitlines()
    payload = json.loads(line)
    assert list(payload.keys()) == ["messages"]
    assert payload["messages"][0]["role"] == "user"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_export.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.export'`.

- [ ] **Step 3: Write the minimal implementation**

`personalised_agents/export/__init__.py`: empty.

`personalised_agents/export/exporter.py`:

```python
"""Join reviewed decisions with candidates to produce the two final
artifacts. Edited examples go back through the grounding validator — a human
edit can hallucinate as easily as a model can."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import json
from pathlib import Path

from personalised_agents.curate.store import Decision
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.candidates import Candidate
from personalised_agents.synthesize.validate import validate_example


@dataclass(frozen=True)
class ExportResult:
    dataset: tuple[tuple[dict, ...], ...]
    preferences: tuple[dict, ...]
    counts: dict[str, int]


def select(
    candidates: Sequence[Candidate],
    decisions: dict[str, Decision],
    pages_by_id: dict[str, PageRecord],
) -> ExportResult:
    dataset: list[tuple[dict, ...]] = []
    preferences: list[dict] = []
    counts = {
        "explicit_keep": 0, "edited": 0, "auto_accepted": 0,
        "rejected": 0, "bounced_edits": 0, "needs_review": 0,
    }

    for candidate in candidates:
        decision = decisions.get(candidate.candidate_id)
        if decision is None or decision.mode != "examples":
            if candidate.auto_accept:
                dataset.append(candidate.messages)
                counts["auto_accepted"] += 1
            else:
                counts["needs_review"] += 1
            continue

        original_last = candidate.messages[-1]["content"]
        prompt = [dict(m) for m in candidate.messages[:-1]]

        if decision.verdict == "keep":
            dataset.append(candidate.messages)
            counts["explicit_keep"] += 1
        elif decision.verdict == "reject":
            counts["rejected"] += 1
            preferences.append({
                "prompt": prompt, "chosen": None,
                "rejected": original_last, "reason": decision.reason,
            })
        elif decision.verdict == "edit":
            edited = [dict(m) for m in (decision.payload or {}).get("messages", [])]
            hard, _ = validate_example(
                candidate.example_type, edited, candidate.grounding, pages_by_id
            )
            if hard:
                counts["bounced_edits"] += 1
                continue
            dataset.append(tuple(edited))
            counts["edited"] += 1
            preferences.append({
                "prompt": prompt, "chosen": edited[-1]["content"],
                "rejected": original_last, "reason": decision.reason,
            })

    return ExportResult(tuple(dataset), tuple(preferences), counts)


def write_dataset(message_lists: Sequence[Sequence[dict]], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for messages in message_lists:
            handle.write(json.dumps({"messages": list(messages)}, ensure_ascii=False) + "\n")
    return len(message_lists)


def write_preferences(preferences: Sequence[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for preference in preferences:
            handle.write(json.dumps(preference, ensure_ascii=False) + "\n")
    return len(preferences)
```

`personalised_agents/export/cli.py`:

```python
"""The `export` subcommand: reviewed candidates -> sft_dataset.jsonl (what
train uploads to Together) + preferences.jsonl (captured, never uploaded)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from personalised_agents.config import load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.fetch import load_pages
from personalised_agents.export.exporter import select, write_dataset, write_preferences
from personalised_agents.synthesize.candidates import read_candidates


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "export", help="Apply review decisions; write the final training dataset"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--candidates", default=None)
    parser.add_argument("--decisions", default="data/decisions.jsonl")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--preferences", default=None)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    synth = load_config(args.config).synthesize
    candidates_path = Path(args.candidates or synth.candidates_path)
    candidates = read_candidates(candidates_path)
    if not candidates:
        print(f"No candidates at {candidates_path}; run synthesize first.", file=sys.stderr)
        return 1

    pages_by_id = {
        p.page_id: p for p in load_pages(Path(args.corpus_dir) / "pages")
    }
    decisions = load_effective_decisions(args.decisions)
    result = select(candidates, decisions, pages_by_id)

    dataset_path = Path(args.dataset or synth.dataset_path)
    preferences_path = Path(args.preferences or synth.preferences_path)
    n_data = write_dataset(result.dataset, dataset_path)
    n_pref = write_preferences(result.preferences, preferences_path)

    c = result.counts
    print(
        f"Dataset: {n_data} examples -> {dataset_path} "
        f"(keeps {c['explicit_keep']}, edits {c['edited']}, auto {c['auto_accepted']})"
    )
    print(f"Preferences: {n_pref} -> {preferences_path} (local only; never uploaded)")
    if c["bounced_edits"]:
        print(f"{c['bounced_edits']} edited examples failed re-validation and were excluded.", file=sys.stderr)
    if c["needs_review"]:
        print(
            f"{c['needs_review']} flagged candidates are still unreviewed — "
            "they were EXCLUDED. Review them: personalised-agents curate",
            file=sys.stderr,
        )
    return 0
```

Register in `personalised_agents/cli.py` (`from personalised_agents.export import cli as export_cli`, `export_cli.add_parser(subparsers)`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_export.py tests/test_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/export personalised_agents/cli.py tests/test_export.py
git commit -m "feat: export stage with edit revalidation and preference capture"
```

---

### Task 9: Examples queue and API extensions (TypeScript)

**Files:**
- Modify: `web/server/queue.ts`, `web/server/app.ts`
- Test: `web/test/examples-api.test.ts`

**Interfaces:**
- Consumes: `store.ts` (loadEffectiveDecisions), existing `makeApp`.
- Produces:
  - `queue.ts`: `examplesQueue(dataDir)` — reads `sft_candidates.jsonl`; undecided candidates surfaced as: ALL flagged ones (sorted by `flags.length` desc, then candidate_id), followed by the deterministic 5% audit sample of unflagged ones (`parseInt(candidate_id.slice(0, 8), 16) % 20 === 0`); item shape `{item_id, example_type, messages, grounding_count, flags}`; `decided` counts effective `mode==="examples"` decisions; `total` = flagged + sampled (the reviewable universe, so progress can reach 100%); plus `reason_tally: Record<string, number>` from reject decisions (code = `reason.split(":")[0].trim()`).
  - `app.ts`: `GET /api/queue/examples` wired; decision validation becomes per-mode: `domains`/`pages` allow `keep|veto|undecided` (unchanged); `examples` allows `keep|edit|reject|undecided`, where `edit` requires `payload.messages` as a non-empty array of `{role, content}` objects and `reject` requires a non-empty string `reason` whose code (before optional `:`) is one of `hallucinated|generic|wrong-tone|bad-grounding|other`. Persisted line keeps the existing six-key pick.

- [ ] **Step 1: Write the failing test**

`web/test/examples-api.test.ts`:

```ts
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { examplesQueue } from "../server/queue";
import { appendDecision, loadEffectiveDecisions } from "../server/store";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, init: RequestInit = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    ...init,
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...(init.headers ?? {}) },
  });

// ids chosen so the sample rule is controlled: parseInt(first8,16)%20===0 only for "00000000..."
const FLAGGED_ID = "1".repeat(64);
const SAMPLED_ID = "0".repeat(64);
const UNSAMPLED_ID = "3".repeat(64);

function candidate(id: string, flags: string[]) {
  return {
    candidate_id: id, example_type: "recall",
    messages: [
      { role: "user", content: "what did I read?" },
      { role: "assistant", content: "A page." },
    ],
    grounding: ["aa"], flags, auto_accept: flags.length === 0,
  };
}

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-ex-"));
  writeFileSync(
    join(dataDir, "sft_candidates.jsonl"),
    [candidate(FLAGGED_ID, ["short-answer"]), candidate(SAMPLED_ID, []), candidate(UNSAMPLED_ID, [])]
      .map((c) => JSON.stringify(c))
      .join("\n") + "\n",
  );
});

describe("examplesQueue", () => {
  test("flagged first, then the 5% audit sample; unsampled unflagged excluded", () => {
    const queue = examplesQueue(dataDir);
    expect(queue.items.map((i: any) => i.item_id)).toEqual([FLAGGED_ID, SAMPLED_ID]);
    expect(queue.total).toBe(2);
    expect(queue.items[0].flags).toEqual(["short-answer"]);
    expect(queue.items[0].grounding_count).toBe(1);
  });

  test("decisions remove items and build the reason tally", () => {
    appendDecision(join(dataDir, "decisions.jsonl"), {
      item_id: FLAGGED_ID, mode: "examples", verdict: "reject",
      ts: "2026-09-01T00:00:00+00:00", reason: "generic: too bland",
    });
    const queue = examplesQueue(dataDir);
    expect(queue.items.map((i: any) => i.item_id)).toEqual([SAMPLED_ID]);
    expect(queue.decided).toBe(1);
    expect(queue.reason_tally).toEqual({ generic: 1 });
  });
});

describe("examples decision validation", () => {
  const post = (app: ReturnType<typeof makeApp>, body: unknown) =>
    app.request(
      req("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    );

  const base = {
    item_id: FLAGGED_ID, mode: "examples", ts: "2026-09-01T00:00:00+00:00",
  };

  test("queue route responds", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await app.request(req("/api/queue/examples"))).status).toBe(200);
  });

  test("edit requires payload.messages; reject requires a coded reason", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect((await post(app, { decisions: [{ ...base, verdict: "edit" }] })).status).toBe(400);
    expect(
      (await post(app, {
        decisions: [{ ...base, verdict: "edit", payload: { messages: [{ role: "user", content: "q" }, { role: "assistant", content: "a" }] } }],
      })).status,
    ).toBe(200);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject", reason: "nonsense-code" }] })).status).toBe(400);
    expect((await post(app, { decisions: [{ ...base, verdict: "reject", reason: "wrong-tone: too formal" }] })).status).toBe(200);
  });

  test("edit payload and reject reason are persisted", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    await post(app, {
      decisions: [{ ...base, verdict: "reject", reason: "hallucinated" }],
    });
    const stored = loadEffectiveDecisions(join(dataDir, "decisions.jsonl"));
    expect(stored.get(FLAGGED_ID)?.reason).toBe("hallucinated");
  });

  test("domains mode still rejects examples-only verdicts", async () => {
    const app = makeApp({ dataDir, token: TOKEN });
    expect(
      (await post(app, { decisions: [{ ...base, mode: "domains", verdict: "edit", payload: { messages: [{ role: "user", content: "q" }] } }] })).status,
    ).toBe(400);
  });
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/examples-api.test.ts`
Expected: FAIL — `examplesQueue` is not exported.

- [ ] **Step 3: Write the implementation**

In `web/server/queue.ts`, add:

```ts
export interface ExampleItem {
  item_id: string;
  example_type: string;
  messages: { role: string; content: string }[];
  grounding_count: number;
  flags: string[];
}

function inAuditSample(candidateId: string): boolean {
  return parseInt(candidateId.slice(0, 8), 16) % 20 === 0;
}

export function examplesQueue(dataDir: string) {
  const path = join(dataDir, "sft_candidates.jsonl");
  if (!existsSync(path)) return { items: [], decided: 0, total: 0, reason_tally: {} };
  const effective = loadEffectiveDecisions(decisionsPath(dataDir));

  const reason_tally: Record<string, number> = {};
  for (const decision of effective.values()) {
    if (decision.mode === "examples" && decision.verdict === "reject" && decision.reason) {
      const code = decision.reason.split(":")[0].trim();
      reason_tally[code] = (reason_tally[code] ?? 0) + 1;
    }
  }

  const flagged: ExampleItem[] = [];
  const sampled: ExampleItem[] = [];
  let decided = 0;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const c = JSON.parse(line);
    const decision = effective.get(c.candidate_id);
    if (decision && decision.mode === "examples") {
      decided += 1;
      continue;
    }
    const item: ExampleItem = {
      item_id: c.candidate_id, example_type: c.example_type,
      messages: c.messages, grounding_count: c.grounding.length, flags: c.flags,
    };
    if (c.flags.length > 0) flagged.push(item);
    else if (inAuditSample(c.candidate_id)) sampled.push(item);
  }
  flagged.sort(
    (a, b) => b.flags.length - a.flags.length ||
      (a.item_id < b.item_id ? -1 : a.item_id > b.item_id ? 1 : 0),
  );
  const items = [...flagged, ...sampled];
  return { items, decided, total: items.length + decided, reason_tally };
}
```

In `web/server/app.ts`, replace the single-enum validation with per-mode rules and wire the route:

```ts
const REVIEW_VERDICTS: Record<string, Set<string>> = {
  domains: new Set(["keep", "veto", "undecided"]),
  pages: new Set(["keep", "veto", "undecided"]),
  examples: new Set(["keep", "edit", "reject", "undecided"]),
};
const REASON_CODES = new Set(["hallucinated", "generic", "wrong-tone", "bad-grounding", "other"]);

function validDecision(d: unknown): d is Decision {
  if (typeof d !== "object" || d === null) return false;
  const x = d as Record<string, unknown>;
  const basic =
    typeof x.item_id === "string" && HEX64.test(x.item_id) &&
    typeof x.mode === "string" && x.mode in REVIEW_VERDICTS &&
    typeof x.verdict === "string" && REVIEW_VERDICTS[x.mode].has(x.verdict) &&
    typeof x.ts === "string" && !Number.isNaN(Date.parse(x.ts));
  if (!basic) return false;
  if (x.verdict === "edit") {
    const messages = (x.payload as Record<string, unknown> | undefined)?.messages;
    return (
      Array.isArray(messages) && messages.length > 0 &&
      messages.every(
        (m) => typeof m === "object" && m !== null &&
          typeof (m as Record<string, unknown>).role === "string" &&
          typeof (m as Record<string, unknown>).content === "string",
      )
    );
  }
  if (x.verdict === "reject") {
    if (typeof x.reason !== "string" || !x.reason.trim()) return false;
    return REASON_CODES.has(x.reason.split(":")[0].trim());
  }
  return true;
}
```

and in the queue route add `if (mode === "examples") return c.json(examplesQueue(dataDir));` (import it). The existing `MODES` set used by the route check gains `"examples"` (or is replaced by `mode in REVIEW_VERDICTS`-style handling — keep the 404 for anything else).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test && npm run build`
Expected: all suites green (new file + existing untouched behaviour), build clean.

- [ ] **Step 5: Commit**

```bash
git add web/server/queue.ts web/server/app.ts web/test/examples-api.test.ts
git commit -m "feat: examples queue with audit sampling and per-mode decision validation"
```

---

### Task 10: Examples mode UI

**Files:**
- Create: `web/src/keys.ts`, `web/src/ExamplesMode.tsx`
- Modify: `web/src/App.tsx`, `web/src/useReview.ts`
- Test: `web/test/examples-mode.test.tsx`

**Interfaces:**
- Consumes: `useReview`, existing modes.
- Produces:
  - `keys.ts`: `guardedKey(handler: (key: string) => void): (event: KeyboardEvent) => void` — the existing modifier/input guard extracted from App so every mode shares it.
  - `useReview.verdict` gains options: `verdict(v: string, opts?: { payload?: object; reason?: string })` — opts spread into the recorded decision (only when present). `bulkVerdict` unchanged.
  - `App.tsx`: third tab `examples`; the shared k/s/u keys stay in App via `guardedKey`; `v` remains veto for domains/pages; for examples, App passes the review object down and ExamplesMode adds its own `guardedKey` listener for `e` (edit) and `r` (reject); the progress header additionally shows the reason tally when the queue provides one (the hook exposes `extra` — see below).
  - `useReview` also exposes `extra: Record<string, unknown>` — any queue-response fields beyond items/decided/total (so `reason_tally` reaches the UI without a hook change per mode).
  - `ExamplesMode.tsx`: renders type badge + flags + message bubbles (`.bubble.user` / `.bubble.assistant`); `e` opens a textarea prefilled with the last assistant content, Save records `verdict("edit", {payload: {messages: <original with last assistant replaced>}})`, Cancel closes; `r` shows five reason buttons (the REASON_CODES), clicking one records `verdict("reject", {reason: code})`; `k` keeps (wired in App); done-state and "nothing to review" empty state (total 0 → "run synthesize first").
  - `styles.css` additions: `.bubble`, `.bubble.user`, `.bubble.assistant`, `.flags`, `.reasons button`, `.tally`.

- [ ] **Step 1: Write the failing test**

`web/test/examples-mode.test.tsx`:

```tsx
// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const ITEM = {
  item_id: "1".repeat(64),
  example_type: "recall",
  messages: [
    { role: "user", content: "what did I read about widgets?" },
    { role: "assistant", content: "You read the Widget Guide." },
  ],
  grounding_count: 1,
  flags: ["short-answer"],
};

let posted: any[];

beforeEach(() => {
  posted = [];
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (String(url).includes("/api/queue/examples")) {
      return new Response(
        JSON.stringify({ items: [ITEM], decided: 2, total: 3, reason_tally: { generic: 2 } }),
        { status: 200 },
      );
    }
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    if (String(url).includes("/api/decisions")) {
      posted.push(JSON.parse(String(init!.body)));
      return new Response(JSON.stringify({ appended: 1 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function openExamples() {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "examples" }));
  await waitFor(() => screen.getByText(/Widget Guide/));
}

test("examples tab shows messages, flags and the reason tally", async () => {
  await openExamples();
  expect(screen.getByText("what did I read about widgets?")).toBeTruthy();
  expect(screen.getByText(/short-answer/)).toBeTruthy();
  expect(screen.getByText(/generic: 2/)).toBeTruthy();
});

test("r shows reason buttons and records a coded reject", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "r" });
  fireEvent.click(await screen.findByRole("button", { name: "wrong-tone" }));
  await waitFor(() => expect(posted.length).toBe(1));
  const decision = posted[0].decisions[0];
  expect(decision.verdict).toBe("reject");
  expect(decision.reason).toBe("wrong-tone");
  expect(decision.mode).toBe("examples");
});

test("e opens an editor and saving records an edit with full messages", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "e" });
  const box = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: "You read the Widget Guide, twice." } });
  fireEvent.click(screen.getByRole("button", { name: /save/i }));
  await waitFor(() => expect(posted.length).toBe(1));
  const decision = posted[0].decisions[0];
  expect(decision.verdict).toBe("edit");
  expect(decision.payload.messages[1].content).toBe("You read the Widget Guide, twice.");
  expect(decision.payload.messages[0].content).toBe("what did I read about widgets?");
});

test("typing in the editor does not trigger k/e/r shortcuts", async () => {
  await openExamples();
  fireEvent.keyDown(window, { key: "e" });
  const box = await screen.findByRole("textbox");
  fireEvent.keyDown(box, { key: "r" });
  expect(screen.queryByRole("button", { name: "hallucinated" })).toBeNull();
});
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd web && npx vitest run test/examples-mode.test.tsx`
Expected: FAIL — no `examples` tab exists.

- [ ] **Step 3: Write the implementation**

`web/src/keys.ts`:

```ts
export function guardedKey(handler: (key: string) => void) {
  return (event: KeyboardEvent) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target as HTMLElement | null;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
    handler(event.key);
  };
}
```

In `web/src/useReview.ts`: change `record` and the public `verdict` to accept `opts?: { payload?: object; reason?: string }`, spreading `...(opts?.payload ? { payload: opts.payload } : {})` and `...(opts?.reason ? { reason: opts.reason } : {})` into the recorded entry; add `extra` state set from the queue response (`const { items, decided, total, ...extra } = queue;` — store `extra`) and return it. Refactor `App.tsx`'s existing keydown effect to use `guardedKey` (behaviour identical; the manual guard moves into the helper).

`web/src/ExamplesMode.tsx`:

```tsx
import { useEffect, useState } from "react";
import { guardedKey } from "./keys";
import type { useReview } from "./useReview";

const REASONS = ["hallucinated", "generic", "wrong-tone", "bad-grounding", "other"];

interface Message { role: string; content: string }

export function ExamplesMode({ review }: { review: ReturnType<typeof useReview> }) {
  const [panel, setPanel] = useState<"none" | "edit" | "reject">("none");
  const [draft, setDraft] = useState("");
  const item = review.current as
    | { example_type: string; messages: Message[]; grounding_count: number; flags: string[] }
    | undefined;

  useEffect(() => {
    const onKey = guardedKey((key) => {
      if (!item || panel !== "none") return;
      if (key === "e") {
        setDraft(item.messages[item.messages.length - 1]?.content ?? "");
        setPanel("edit");
      } else if (key === "r") setPanel("reject");
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [item, panel]);

  useEffect(() => setPanel("none"), [review.position]);

  if (!item) {
    return review.total === 0 ? (
      <p className="meta">nothing to review — run synthesize first</p>
    ) : (
      <p className="done">all done — every flagged example is decided</p>
    );
  }

  const saveEdit = () => {
    const messages = item.messages.slice(0, -1).concat([
      { ...item.messages[item.messages.length - 1], content: draft },
    ]);
    review.verdict("edit", { payload: { messages } });
    setPanel("none");
  };

  return (
    <div className="card">
      <p className="meta">
        {item.example_type} · {item.grounding_count} grounding refs
        {item.flags.length > 0 && <span className="flags"> · flags: {item.flags.join(", ")}</span>}
      </p>
      {item.messages.map((message, index) => (
        <p key={index} className={`bubble ${message.role}`}>{message.content}</p>
      ))}
      {panel === "edit" && (
        <div>
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={6} style={{ width: "100%" }} />
          <p>
            <button onClick={saveEdit}>save edit</button>{" "}
            <button onClick={() => setPanel("none")}>cancel</button>
          </p>
        </div>
      )}
      {panel === "reject" && (
        <p className="reasons">
          {REASONS.map((code) => (
            <button key={code} onClick={() => { review.verdict("reject", { reason: code }); setPanel("none"); }}>
              {code}
            </button>
          ))}
          <button onClick={() => setPanel("none")}>cancel</button>
        </p>
      )}
      <p className="keys">
        <kbd>k</kbd> keep · <kbd>e</kbd> edit · <kbd>r</kbd> reject · <kbd>s</kbd> skip · <kbd>u</kbd> undo
      </p>
    </div>
  );
}
```

In `web/src/App.tsx`: `Mode` becomes `"domains" | "pages" | "examples"`; the tab map gains `"examples"`; `ModeView` renders `<ExamplesMode review={review} />` for it; the App-level `guardedKey` handler keeps `k`(keep)/`s`/`u` for all modes and `v`(veto) for domains/pages only; below the progress header, when `review.extra.reason_tally` has entries render `<p className="tally">{Object.entries(...).map(([c, n]) => `${c}: ${n}`).join(" · ")}</p>`.

Append to `web/src/styles.css`:

```css
.bubble { padding: 0.5rem 0.8rem; margin: 0.4rem 0; border-left: 3px solid #ccc; white-space: pre-wrap; }
.bubble.user { border-color: #46f; background: #f4f6ff; }
.bubble.assistant { border-color: #2a7; background: #f2fbf6; }
.flags { color: #b40; }
.reasons button { margin-right: 0.4rem; }
.tally { color: #666; font-size: 0.85rem; }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd web && npm test && npm run build`
Expected: all suites green (new tests + all existing mode/hook tests unchanged), build clean.

- [ ] **Step 5: Commit**

```bash
git add web/src web/test/examples-mode.test.tsx
git commit -m "feat: examples review mode with edit and coded rejects"
```

---

### Task 11: Wiring, docs, synthetic end-to-end

**Files:**
- Modify: `README.md`
- Test: `tests/test_pipeline_e2e.py`

**Interfaces:**
- Consumes: everything.
- Produces: a synthetic end-to-end test proving corpus → synthesize (faked batch) → decision → export round-trips; README stage 3/export docs + cost rows.

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline_e2e.py`:

```python
"""Synthetic end-to-end: corpus -> synthesize -> review decision -> export.
No network: batch client and generic fetcher are faked at the CLI seams."""

import json

import pytest

import personalised_agents.synthesize.cli as synth_cli
from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.synthesize.candidates import read_candidates

GOOD = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the page titled Guide; it covered setup and usage in depth. " * 4},
    ]
})


@pytest.fixture
def world(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    for i in range(30):
        write_page(
            PageRecord(
                url=f"https://docs.example.com/{i}", title="Guide", domain="docs.example.com",
                text="body " * 50, status="ok", fetched_at="t", visit_count=1,
                total_dwell_seconds=60, score=100 - i, summary="About the guide.",
            ),
            corpus / "pages",
        )
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: GOOD for r in requests}

    monkeypatch.setattr(synth_cli, "make_batch_client", lambda config: FakeBatch())
    monkeypatch.setattr(
        synth_cli, "FETCH_GENERIC",
        lambda url: json.dumps({"instruction": "Q?", "context": "", "response": "A."}),
    )
    config = tmp_path / "config.yaml"
    config.write_text("synthesize:\n  total_examples: 10\n  holdout_fraction: 0.1\n")
    return {"tmp": tmp_path, "corpus": corpus, "config": config}


def test_full_synthetic_pipeline(world, capsys):
    tmp, corpus, config = world["tmp"], world["corpus"], world["config"]
    common = ["--config", str(config), "--corpus-dir", str(corpus),
              "--decisions", str(tmp / "decisions.jsonl")]

    assert main(["synthesize", *common,
                 "--out", str(tmp / "cands.jsonl"),
                 "--rejects", str(tmp / "rejects.jsonl"),
                 "--holdout", str(tmp / "holdout.json")]) == 0
    candidates = read_candidates(tmp / "cands.jsonl")
    assert candidates

    flagged = [c for c in candidates if c.flags]
    if flagged:  # reject one flagged candidate through the store, like the app would
        append_decision(tmp / "decisions.jsonl", Decision(
            item_id=flagged[0].candidate_id, mode="examples", verdict="reject",
            ts="2026-09-01T00:00:00+00:00", reason="generic",
        ))

    assert main(["export", *common,
                 "--candidates", str(tmp / "cands.jsonl"),
                 "--dataset", str(tmp / "sft_dataset.jsonl"),
                 "--preferences", str(tmp / "preferences.jsonl")]) == 0

    dataset = [json.loads(l) for l in (tmp / "sft_dataset.jsonl").read_text().splitlines()]
    assert dataset and all(set(d) == {"messages"} for d in dataset)
    if flagged:
        prefs = [json.loads(l) for l in (tmp / "preferences.jsonl").read_text().splitlines()]
        assert prefs[0]["rejected"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_pipeline_e2e.py -v`
Expected: FAIL only if earlier tasks are incomplete; once Tasks 1-8 are merged it should PASS — the point of this step is to catch integration drift. If it passes immediately, continue.

- [ ] **Step 3: README**

Add after the curate section:

```markdown
Stage 3 — synthesize training candidates (uses `claude-sonnet-5` via the
Batches API; expect a few dollars for ~3,000 examples):

    personalised-agents synthesize

Every candidate is grounded in your corpus and checked by a validator —
anything referencing pages you never visited is rejected outright. Doubtful
candidates get flags; review them in the **examples** tab of
`personalised-agents curate` (`k` keep · `e` edit · `r` reject-with-reason).
About 10% generic instruction data (databricks-dolly-15k) is mixed in to
protect general ability, and ~10% of your corpus is held out for evaluation
and never used in training examples.

Then produce the final artifacts:

    personalised-agents export

`data/sft_dataset.jsonl` is what the train stage will upload to Together AI —
and nothing else is. `data/preferences.jsonl` (your edit/reject signals)
stays local.
```

Cost table: add `| synthesize | a few dollars (Sonnet, batched) |` and `| export | free (local) |`.

- [ ] **Step 4: Run everything**

Run: `uv run pytest tests/ -q` and `cd web && npm test && npm run build`
Expected: all green.

- [ ] **Step 5: Confirm nothing personal is staged**

Run: `git status --short` — no `data/` entries.

- [ ] **Step 6: Commit**

```bash
git add README.md tests/test_pipeline_e2e.py
git commit -m "docs: synthesize and export stages; synthetic end-to-end test"
```

---

## Done when

- `uv run pytest` and `cd web && npm test && npm run build` all green; no test touches the network or an API.
- On real data: `personalised-agents synthesize` (with `ANTHROPIC_API_KEY`) writes candidates/rejects/holdout; the curate examples tab shows flagged candidates with working keep/edit/reject; `personalised-agents export` writes `sft_dataset.jsonl` in `{"messages": [...]}` lines and `preferences.jsonl`, excluding rejects and unreviewed flagged candidates.
- Page-vetoed and held-out pages provably never appear in any candidate's grounding.
- `data/` still gitignored; nothing personal in any commit.
