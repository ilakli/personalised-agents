# Evaluate Benchmark (Plan 6a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `personalised-agents evaluate`: build and freeze a reviewed ~120-question eval set, generate answers from four arms (base, fine-tuned and cheat-sheet Qwen3.5-4B on Modal + vLLM; GPT via OpenAI), judge every pair blind with Claude in both orders, and write an arena-style report — runnable on the three baseline arms before training.

**Architecture:** Pure, deterministic cores — `sources.py` (what questions are drawn from), `evalset.py` (draft, freeze, the frozen file), `arms.py` (contestants and fingerprints), `runner.py` (what to generate), `judge.py` (battles and verdicts), `report.py` (Bradley–Terry, bootstrap, health) — around three network seams: the existing `claude_batch.AnthropicBatchClient` (made resumable), `backends.ModalGenerator` and `backends.OpenAIGenerator`. Every result is an append-only JSON line keyed by the eval-set hash and the arm's fingerprint, so any interruption resumes and any changed input re-runs only what it affects.

**Tech Stack:** Python 3.12 via `uv` (pytest). New dependencies: `modal` (client; vLLM runs only inside Modal's container) and `openai`. Existing: `anthropic`, `scikit-learn` (TF-IDF), `pyyaml`.

**Spec:** `docs/superpowers/specs/2026-10-23-evaluate-benchmark-design.md` (read it first; it amends the main, intent, train and curation specs).

**Not in this plan:** `curate --mode eval` / `--mode chat` and the daily-usage report (plan 6b, spec §12).

## Global Constraints

- Privacy contract: `data/` is gitignored and so is `*.jsonl` everywhere — **never commit a `.jsonl` fixture**; build corpora and records inside tests with `tmp_path`. No real domains or personal data in code, tests or docs (use `docs.example.com`).
- Secrets are env-only: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` via `config.require_env`; Modal's own token (`~/.modal.toml` or `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`). Never on disk in this repo, never printed.
- **No network in any test, and no test imports `modal` or `vllm`.** Fake every seam at the CLI (`monkeypatch.setattr(evaluate_cli, "make_batch_client", ...)` etc.), exactly like `tests/test_train_cli.py` fakes `make_client`. `OpenAIGenerator` and `AnthropicBatchClient` are only constructed in tests with an injected fake SDK, or with no key (to assert `MissingSecretError`).
- No arm name, model name, backend or fingerprint ever appears in a judge request (spec §4).
- Every vLLM request disables thinking (`chat_template_kwargs={"enable_thinking": False}`); `<think>` blocks are stripped from every stored answer.
- Fingerprints and the eval-set hash go through `curate.store.canonical_json`, which rejects floats: render float settings with `repr` as strings.
- Records are appended, never rewritten; readers ignore records whose eval-set hash, fingerprint or judge model is not current.
- Nothing is sent to Anthropic, Modal or OpenAI before the cost confirmation (or `--yes`); EOF at the prompt means no.
- Run every command from the repo root: `uv run pytest ...`. Commit after each task with a conventional-commit message ending in `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Spec deviations (deliberate, discovered while planning)

Research on 2026-10-23 resolved spec §13; these follow from it.

1. **vLLM `0.32.0`** (latest stable, 2026-10-18; Qwen3.5 needs ≥ 0.17.0) silently ignores PEFT adapters trained on `Qwen3_5ForCausalLM`: their keys (`base_model.model.model.layers.…`) match no module of vLLM's `Qwen3_5ForConditionalGeneration`, and the base weights run with no error ([vllm#49354](https://github.com/vllm-project/vllm/issues/49354); fix [#62224](https://github.com/vllm-project/vllm/pull/62224) is unreleased). The container therefore renames `base_model.model.model.` → `base_model.model.model.language_model.` before loading. Two guards catch a silent no-op anyway: vLLM arms share **one seed per item** (not per arm), so a no-op adapter yields answers byte-identical to base and the report warns; and `--smoke` also runs the adapter, when one exists, and fails if its answers equal base's.
2. **Adapter transfer:** Modal arguments above ~100 MB can fail (`RequestSizeError`), and an r=16 adapter in fp32 can exceed that. The adapter goes to a named Volume (`personalised-agents-adapters`) under `<run_id>-<sha12>/`, is deleted when the run ends, and the pending deletion is recorded in `state.json` first so the next run removes a leftover.
3. **GPT arm default `gpt-6.1-sol`** ($2 / $10 per 1M tokens), not the flagship `gpt-6-astra` ($10 / $50), which would cost ~$15–30 per run against the spec's $1–3. Both are reasoning models; default reasoning effort; `max_output_tokens` 25,000 (it includes reasoning tokens). Config value.
4. **Judge and generator `claude-sonnet-5`** (legacy but available, $2 / $10, batch half price), the model the rest of the pipeline uses; `max_tokens` 1,024 for both so any thinking cannot truncate the JSON.
5. **Config is flat:** the spec's nested `sampling:` and `prices:` become top-level `evaluate:` keys (`_build_section` maps top-level keys only). The vLLM version is a code constant (`vllm_side.VLLM_VERSION`) because the Modal image is built at import time; it enters every vLLM arm's fingerprint.
6. **`evalset.py` is split:** source drawing lives in `sources.py`; `costs.py` holds the estimate; `batches.py` holds the `state.json`-backed resumable batch helper; `vllm_side.py` holds the container's pure helpers. Spec §8's other modules are as written.
7. **Sampling** from the Qwen3.5-4B model card (non-thinking, general): temperature 0.7, top_p 0.8, top_k 20, min_p 0.0, presence_penalty 1.5. Base revision pinned to `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. vLLM loads it with `language_model_only=True` (the checkpoint is multimodal).
8. Judge requests carry the eval-set hash and judge model in their saved metadata, so a batch reattached after a config change is recorded under the values it was actually sent with.

## Review Focus

Inputs the spec implies but no task would otherwise exercise; each line's test is added to the owning task.

1. **Ctrl-C mid-append leaves a torn last line** in `answers.jsonl` / `judgments.jsonl` — the next run must read every complete record and append on a fresh line, not glue JSON onto the fragment. → Task 2 `test_read_skips_a_torn_last_line_and_blank_lines`, `test_append_after_a_torn_line_starts_a_fresh_line`.
2. **A draft edited into broken YAML, or emptied entirely** — freeze must print a clear problem list, not a traceback; an empty draft reports each family below its minimum. → Task 5 `test_broken_yaml_is_a_freeze_problem`, `test_empty_draft_reports_every_family_short`.
3. **All-digit page ids in the draft** (`0123456789012345`) — YAML would read them as integers (or octal); they must round-trip as strings. → Task 4 `test_draft_round_trips_tricky_prompts_and_numeric_page_ids`.
4. **Judge replies that are valid but loose** (ints `1`/`2`, `"Tie"`, extra keys, fenced JSON) are accepted; a truncated reply is recorded invalid and re-planned. → Task 10 `test_parse_verdict_accepts_loose_but_valid_replies`, `test_invalid_verdicts_are_recorded_and_replanned`.
5. **An adapter that silently does nothing** — fine-tuned answers identical to base must be called out in the report, and `--smoke` must fail. → Task 11 `test_identical_finetuned_answers_raise_a_warning`, Task 12 `test_smoke_fails_when_the_adapter_changes_nothing`.

## File Structure

Python (create), all under `personalised_agents/evaluate/` unless noted:
- `__init__.py` — empty package marker.
- `store.py` — `EvalPaths`, `append_records`, `read_records`, `load_state`, `save_state`.
- `sources.py` — `FAMILIES`, `EvalInputs`, `load_inputs`, `SourceSpec`, `distinct_unseen`, `draw_sources`.
- `evalset.py` — `parse_json_reply`, `build_generation_requests`, `parse_generated_prompt`, `render_draft`, `read_draft`, `build_manifest`, `FreezeError`, `freeze_draft`, `evalset_hash`, `write_evalset`, `EvalItem`, `Evalset`, `EvalsetError`, `load_evalset`, `MAX_PROMPT_CHARS`.
- `batches.py` — `ResumableBatchClient`, `run_batch`, `pending_meta`, `clear_batch`.
- `arms.py` — `ARMS`, `VLLM`, `OPENAI`, `AdapterInfo`, `Arm`, `cheatsheet_text`, `adapter_digest`, `current_adapter`, `build_arms`, `messages_for`, `strip_think`.
- `vllm_side.py` — `VLLM_VERSION`, `MAX_MODEL_LEN`, `lora_rank_slot`, `remap_lora_key`, `needs_remap`, `sampling_kwargs`, `result_record`. Pure; imported by `modal_app.py` inside the container.
- `modal_app.py` — the Modal app, image, Volumes and `Engine` class. Imported only by `backends.ModalGenerator`.
- `backends.py` — `GenRequest`, `GenResult`, `Generator`, `modal_configured`, `MODAL_SETUP_HINT`, `AdapterUploads`, `ModalGenerator`, `OpenAIGenerator`.
- `runner.py` — `answer_key`, `request_seed`, `current_answers`, `plan_generation`, `run_generation`, `read_user_turns`, `training_files`, `contaminated_items`.
- `judge.py` — `DIMENSIONS`, `RUBRIC_VERSION`, `Battle`, `plan_battles`, `plan_confab`, `build_judge_batch`, `parse_verdict`, `parse_confab`, `judgment_records`, `done_keys`, `title_hit`.
- `report.py` — `Outcome`, `reconcile`, `bradley_terry`, `leaderboard`, `WinRate`, `win_rate`, `bootstrap`, `pretraining_check`, `ReportData`, `build_report`.
- `costs.py` — `RunEstimate`, `estimate_drafting`, `estimate_run`.
- `cli.py` — the `evaluate` subcommand; factories `make_batch_client`, `make_vllm_generator`, `make_gpt_generator`.
- `tests/eval_fakes.py` — `page`, `make_inputs`, `write_corpus`, `FakeBatchClient`, `FakeGenerator`, `frozen_evalset` (not collected: no `test_` prefix).
- Tests: `tests/test_evaluate_config.py`, `test_eval_store.py`, `test_eval_sources.py`, `test_eval_draft.py`, `test_eval_freeze.py`, `test_eval_batches.py`, `test_eval_arms.py`, `test_eval_backends.py`, `test_eval_runner.py`, `test_eval_judge.py`, `test_eval_report.py`, `test_evaluate_cli.py`.

Python (modify):
- `personalised_agents/config.py` — `EvaluateConfig`; `Config.evaluate`; `load_config` builds it.
- `config.yaml` — the `evaluate:` section.
- `personalised_agents/claude_batch.py` — `submit` / `wait`; optional injected SDK.
- `personalised_agents/train/runs.py` — `LockHeld` / `TrainLock` take a `process` name.
- `personalised_agents/cli.py` — register `evaluate`.
- `pyproject.toml`, `uv.lock` — `modal`, `openai` (via `uv add`).

Docs: `README.md` (Stage 5 section, "What leaves your machine", cost table); `tests/test_repo_hygiene.py` (README documents evaluate).

Import direction: `evaluate/*` may import `config`, `claude_batch`, `curate.store`, `enrich.*` (records and loaders), `synthesize.inputs`, `synthesize.prompts.SELF_QUESTIONS` and `train.runs`. Only `backends.py` imports `modal_app.py`; only `modal_app.py` imports `modal`/`vllm` at module level. Nothing outside `evaluate/` imports it, except `personalised_agents/cli.py`.

---

### Task 1: `evaluate:` config section and dependencies

**Files:**
- Modify: `personalised_agents/config.py`
- Modify: `config.yaml` (append after the `train:` section's last line, `  models_dir: data/models`)
- Modify: `pyproject.toml`, `uv.lock` (via `uv add`)
- Test: `tests/test_evaluate_config.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `EvaluateConfig` (frozen dataclass) with the fields below; `Config.evaluate: EvaluateConfig`.

- [ ] **Step 1: Write the failing test**

`tests/test_evaluate_config.py`:

```python
from dataclasses import replace
from pathlib import Path

from personalised_agents.config import EvaluateConfig, load_config

REPO = Path(__file__).resolve().parents[1]


def test_evaluate_defaults(tmp_path):
    e = load_config(tmp_path / "nope.yaml").evaluate
    assert e.eval_dir == "data/eval"
    assert (e.seed, e.draft_per_family, e.min_per_family) == (7, 30, 10)
    assert (e.unseen_max_similarity, e.contamination_threshold) == (0.35, 0.8)
    assert (e.generator_model, e.judge_model) == ("claude-sonnet-5", "claude-sonnet-5")
    assert (e.gpt_model, e.gpt_max_output_tokens, e.gpt_workers) == ("gpt-6.1-sol", 25000, 8)
    assert e.hf_repo == "Qwen/Qwen3.5-4B"
    assert e.hf_revision == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert (e.modal_gpu, e.chunk_size, e.max_tokens) == ("L4", 50, 1024)
    assert (e.temperature, e.top_p, e.top_k, e.min_p, e.presence_penalty) == (0.7, 0.8, 20, 0.0, 1.5)
    assert (e.claude_price_in_per_m, e.claude_price_out_per_m) == (2.0, 10.0)
    assert (e.gpt_price_in_per_m, e.gpt_price_out_per_m) == (2.0, 10.0)
    assert e.modal_gpu_per_hour == 0.80


def test_evaluate_overrides_and_ignores_unknown_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("evaluate:\n  min_per_family: 5\n  modal_gpu: A10\n  temperature: 0.5\n  nonsense: 1\n")
    e = load_config(path).evaluate
    assert (e.min_per_family, e.modal_gpu, e.temperature) == (5, "A10", 0.5)
    assert e.chunk_size == 50


def test_shipped_config_matches_the_defaults():
    assert load_config(REPO / "config.yaml").evaluate == EvaluateConfig()


def test_evaluate_config_is_frozen_and_replaceable():
    e = EvaluateConfig()
    assert replace(e, chunk_size=2).chunk_size == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evaluate_config.py -v`
Expected: FAIL with `ImportError: cannot import name 'EvaluateConfig'`.

- [ ] **Step 3: Write minimal implementation**

In `personalised_agents/config.py`, after `TrainConfig`:

```python
@dataclass(frozen=True)
class EvaluateConfig:
    eval_dir: str = "data/eval"
    seed: int = 7
    draft_per_family: int = 30
    min_per_family: int = 10
    unseen_max_similarity: float = 0.35
    contamination_threshold: float = 0.8
    generator_model: str = "claude-sonnet-5"
    judge_model: str = "claude-sonnet-5"
    batch_poll_seconds: int = 30
    gpt_model: str = "gpt-6.1-sol"
    gpt_max_output_tokens: int = 25000
    gpt_workers: int = 8
    hf_repo: str = "Qwen/Qwen3.5-4B"
    hf_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    modal_gpu: str = "L4"
    chunk_size: int = 50
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    claude_price_in_per_m: float = 2.00
    claude_price_out_per_m: float = 10.00
    gpt_price_in_per_m: float = 2.00
    gpt_price_out_per_m: float = 10.00
    modal_gpu_per_hour: float = 0.80
```

Add the field to `Config` after `train`:

```python
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
```

Add the builder after `_build_train`:

```python
def _build_evaluate(section: dict[str, Any]) -> EvaluateConfig:
    return _build_section(EvaluateConfig, section)
```

And in `load_config`, after `train=...`:

```python
        evaluate=_build_evaluate(raw.get("evaluate") or {}),
```

Append to `config.yaml`:

```yaml

evaluate:
  # Stage 5a benchmark. Open-weight arms (base, fine-tuned, cheat-sheet) run
  # on Modal with vLLM; the GPT arm calls OpenAI; Claude judges.
  eval_dir: data/eval
  seed: 7
  # Draft questions per family (you trim them), and the minimum to freeze.
  draft_per_family: 30
  min_per_family: 10
  # recall_unseen pages must be at most this similar (TF-IDF cosine) to
  # every training page.
  unseen_max_similarity: 0.35
  # Eval questions this similar to a training question are excluded from
  # the fine-tuned arm's battles.
  contamination_threshold: 0.8
  generator_model: claude-sonnet-5
  judge_model: claude-sonnet-5
  batch_poll_seconds: 30
  # gpt-6-astra is the flagship but ~5x the price.
  gpt_model: gpt-6.1-sol
  # Includes reasoning tokens.
  gpt_max_output_tokens: 25000
  gpt_workers: 8
  hf_repo: Qwen/Qwen3.5-4B
  hf_revision: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
  modal_gpu: L4
  chunk_size: 50
  max_tokens: 1024
  # Qwen3.5 non-thinking sampling (model card).
  temperature: 0.7
  top_p: 0.8
  top_k: 20
  min_p: 0.0
  presence_penalty: 1.5
  # Prices change — used only for the estimate (USD; per 1M tokens; per GPU hour).
  claude_price_in_per_m: 2.00
  claude_price_out_per_m: 10.00
  gpt_price_in_per_m: 2.00
  gpt_price_out_per_m: 10.00
  modal_gpu_per_hour: 0.80
```

Then add the dependencies:

```bash
uv add modal openai
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_evaluate_config.py tests/test_train_config.py tests/test_config.py -q`
Expected: PASS. `grep -E '"(modal|openai)' pyproject.toml` shows both dependencies.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/config.py config.yaml pyproject.toml uv.lock tests/test_evaluate_config.py
git commit -m "feat(evaluate): evaluate config section; modal and openai dependencies"
```

---

### Task 2: Eval store and a named process lock

**Files:**
- Create: `personalised_agents/evaluate/__init__.py` (empty), `personalised_agents/evaluate/store.py`
- Modify: `personalised_agents/train/runs.py` (`LockHeld`, `TrainLock`)
- Test: `tests/test_eval_store.py`

**Interfaces:**
- Consumes: `train.runs.TrainLock`, `train.runs.LockHeld`.
- Produces: `EvalPaths(root: Path)` with properties `draft, manifest, evalset, answers, judgments, state, report, lock` (all `Path`); `append_records(path, records: Iterable[dict]) -> None`; `read_records(path) -> list[dict]`; `load_state(path) -> dict`; `save_state(path, state: dict) -> None`; `TrainLock(path, process: str = "train")`; `LockHeld(pid: int, process: str = "train")`.

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_store.py`:

```python
import os

import pytest

from personalised_agents.evaluate.store import (
    EvalPaths,
    append_records,
    load_state,
    read_records,
    save_state,
)
from personalised_agents.train.runs import LockHeld, TrainLock


def test_paths_live_under_the_eval_dir(tmp_path):
    paths = EvalPaths(tmp_path / "eval")
    assert paths.draft == tmp_path / "eval" / "draft.yaml"
    assert [p.name for p in (
        paths.manifest, paths.evalset, paths.answers, paths.judgments,
        paths.state, paths.report, paths.lock,
    )] == [
        "draft.manifest.json", "evalset.json", "answers.jsonl", "judgments.jsonl",
        "state.json", "report.md", ".lock",
    ]


def test_append_then_read_round_trips(tmp_path):
    path = tmp_path / "eval" / "answers.jsonl"
    append_records(path, [{"a": 1}, {"b": "é"}])
    append_records(path, [{"c": None}])
    assert read_records(path) == [{"a": 1}, {"b": "é"}, {"c": None}]


def test_missing_file_reads_empty(tmp_path):
    assert read_records(tmp_path / "nope.jsonl") == []


def test_read_skips_a_torn_last_line_and_blank_lines(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n\n{"b": 2}\n{"c": ', encoding="utf-8")
    assert read_records(path) == [{"a": 1}, {"b": 2}]


def test_append_after_a_torn_line_starts_a_fresh_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n{"c": ', encoding="utf-8")
    append_records(path, [{"d": 4}])
    assert read_records(path) == [{"a": 1}, {"d": 4}]


def test_state_round_trips_and_defaults_empty(tmp_path):
    path = tmp_path / "eval" / "state.json"
    assert load_state(path) == {}
    save_state(path, {"batches": {"judge": {"id": "msgbatch_1"}}})
    assert load_state(path) == {"batches": {"judge": {"id": "msgbatch_1"}}}
    assert not (tmp_path / "eval" / "state.json.tmp").exists()


def test_lock_names_the_process_holding_it(tmp_path):
    lock_path = tmp_path / ".lock"
    lock_path.write_text(str(os.getpid()))
    with pytest.raises(LockHeld, match="another evaluate process"):
        with TrainLock(lock_path, process="evaluate"):
            pass


def test_lock_defaults_to_train(tmp_path):
    lock_path = tmp_path / ".lock"
    lock_path.write_text(str(os.getpid()))
    with pytest.raises(LockHeld, match="another train process"):
        with TrainLock(lock_path):
            pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate'`.

- [ ] **Step 3: Write minimal implementation**

Create an empty `personalised_agents/evaluate/__init__.py`.

`personalised_agents/evaluate/store.py`:

```python
"""Files of the evaluate stage, all under evaluate.eval_dir. Answers and
verdicts are append-only JSON lines: a record whose eval-set hash or
fingerprint is no longer current is ignored by readers, never rewritten.
An interruption mid-append can leave a torn last line; readers skip it and
the next append starts on a fresh line."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EvalPaths:
    root: Path

    @property
    def draft(self) -> Path:
        return self.root / "draft.yaml"

    @property
    def manifest(self) -> Path:
        return self.root / "draft.manifest.json"

    @property
    def evalset(self) -> Path:
        return self.root / "evalset.json"

    @property
    def answers(self) -> Path:
        return self.root / "answers.jsonl"

    @property
    def judgments(self) -> Path:
        return self.root / "judgments.jsonl"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def report(self) -> Path:
        return self.root / "report.md"

    @property
    def lock(self) -> Path:
        return self.root / ".lock"


def _ends_mid_line(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"


def append_records(path: str | Path, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = _ends_mid_line(path)
    with path.open("a", encoding="utf-8") as handle:
        if torn:
            handle.write("\n")
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line torn by an interruption
        if isinstance(record, dict):
            out.append(record)
    return out


def load_state(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
```

In `personalised_agents/train/runs.py`, replace `LockHeld` and the start of `TrainLock`:

```python
class LockHeld(RuntimeError):
    def __init__(self, pid: int, process: str = "train") -> None:
        super().__init__(f"another {process} process (pid {pid}) is running; wait for it to finish")
        self.pid = pid
```

```python
class TrainLock:
    """One process at a time per lock file: a double train launch would
    upload the data twice and pay Together's minimum twice; a double
    evaluate would generate and judge everything twice."""

    def __init__(self, path: str | Path, process: str = "train") -> None:
        self.path = Path(path)
        self.process = process
        self.stale_cleared = False
```

and in `__enter__`, pass the process name to both `raise LockHeld(...)` calls:

```python
                if pid is not None and _alive(pid):
                    raise LockHeld(pid, self.process)
```

```python
        raise LockHeld(_read_pid(self.path) or -1, self.process)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_store.py tests/test_train_runs.py tests/test_train_cli.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/__init__.py personalised_agents/evaluate/store.py personalised_agents/train/runs.py tests/test_eval_store.py
git commit -m "feat(evaluate): append-only eval store; lock names its process"
```

---

### Task 3: Eval inputs and the source draw

**Files:**
- Create: `personalised_agents/evaluate/sources.py`, `tests/eval_fakes.py`
- Test: `tests/test_eval_sources.py`

**Interfaces:**
- Consumes: `synthesize.inputs.load_bundle(corpus_dir, decisions_path, *, holdout_fraction) -> CorpusBundle`; `enrich.fetch.load_pages`, `PageRecord`; `enrich.intent.read_intent`.
- Produces:
  - `FAMILIES = ("interest", "curation", "recall_seen", "recall_unseen", "composition", "why_do_i")`.
  - `EvalInputs` (frozen): `train_pages: tuple[PageRecord, ...]`, `heldout_pages: tuple[PageRecord, ...]`, `page_cluster: dict[str, int]`, `cluster_labels: dict[int, str]`, `active_clusters: tuple[int, ...]` (sorted), `profile: str`, `cluster_narratives: dict[int, str]`, `global_narrative: str | None`; method `page(page_id) -> PageRecord | None`.
  - `load_inputs(corpus_dir, decisions_path, *, holdout_fraction: float) -> EvalInputs`.
  - `SourceSpec` (frozen): `id: str`, `family: str`, `page_ids: tuple[str, ...]`, `clusters: tuple[int, ...]`; `to_dict() -> dict`; `SourceSpec.from_dict(dict)`.
  - `distinct_unseen(inputs, max_similarity: float) -> list[PageRecord]`.
  - `draw_sources(inputs, *, per_family: int, seed: int, unseen_max_similarity: float) -> tuple[list[SourceSpec], dict[str, int]]` — the specs, and each short family's shortfall.
  - `tests/eval_fakes.py`: `page(url, title="T", summary="S") -> PageRecord`; `make_inputs(**overrides) -> EvalInputs`; `write_corpus(root: Path, *, clusters: dict[int, list[PageRecord]], labels: dict[int, str], narratives: dict[int, str], global_narrative: str | None, inactive: tuple[int, ...] = ()) -> tuple[Path, Path]` returning `(corpus_dir, decisions_path)`.

- [ ] **Step 1: Write the test helpers**

`tests/eval_fakes.py`:

```python
"""Shared builders and scripted stand-ins for the evaluate tests. No network,
no real data: corpora are written into tmp_path with docs.example.com URLs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.intent import IntentRecord, write_intent
from personalised_agents.evaluate.sources import EvalInputs


def page(url: str, title: str = "T", summary: str = "S") -> PageRecord:
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=100, summary=summary,
    )


def make_inputs(**overrides) -> EvalInputs:
    base = EvalInputs(
        train_pages=(),
        heldout_pages=(),
        page_cluster={},
        cluster_labels={},
        active_clusters=(),
        profile="# Browsing profile\n",
        cluster_narratives={},
        global_narrative="Reviewed global narrative.",
    )
    return replace(base, **overrides)


def write_corpus(
    root: Path,
    *,
    clusters: dict[int, list[PageRecord]],
    labels: dict[int, str],
    narratives: dict[int, str],
    global_narrative: str | None,
    inactive: tuple[int, ...] = (),
) -> tuple[Path, Path]:
    corpus = root / "corpus"
    decisions = root / "decisions.jsonl"
    for members in clusters.values():
        for member in members:
            write_page(member, corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\nReads widely.\n", encoding="utf-8")
    write_clusters(
        [
            Cluster(cid, labels[cid], tuple(p.page_id for p in members), ("docs.example.com",), len(members))
            for cid, members in clusters.items()
        ],
        corpus / "clusters.json",
    )
    records = [
        IntentRecord(
            intent_id=f"intent-{cid}", kind="cluster", cluster_id=cid, label=labels[cid],
            active=cid not in inactive, since="2026-06", stage="exploring",
            narrative=text, evidence_tags=(),
        )
        for cid, text in narratives.items()
    ]
    if global_narrative is not None:
        records.append(IntentRecord(
            intent_id="intent-global", kind="global", cluster_id=None, label="",
            active=True, since="", stage="", narrative=global_narrative, evidence_tags=(),
        ))
    write_intent(records, corpus / "intent.jsonl")
    for record in records:
        append_decision(decisions, Decision(
            item_id=record.intent_id, mode="intent", verdict="keep",
            ts="2026-09-01T00:00:00+00:00",
        ))
    return corpus, decisions
```

- [ ] **Step 2: Write the failing tests**

`tests/test_eval_sources.py`:

```python
from collections import Counter

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.evaluate.sources import (
    FAMILIES,
    SourceSpec,
    distinct_unseen,
    draw_sources,
    load_inputs,
)
from personalised_agents.synthesize.inputs import is_holdout, page_item_id
from tests.eval_fakes import make_inputs, page, write_corpus


def cluster_pages(cid, n):
    return [
        page(
            f"https://docs.example.com/c{cid}/{i}",
            title=f"Topic{cid}x{i} notes",
            summary=f"Notes on word{cid}y{i} and term{cid}z{i}.",
        )
        for i in range(n)
    ]


def corpus_inputs(tmp_path, *, inactive=(), global_narrative="Global story."):
    clusters = {cid: cluster_pages(cid, 10) for cid in (0, 1, 2)}
    corpus, decisions = write_corpus(
        tmp_path,
        clusters=clusters,
        labels={0: "Gardening", 1: "Cycling", 2: "Typography"},
        narratives={0: "Grows tomatoes.", 1: "Commutes by bike.", 2: "Likes serif fonts."},
        global_narrative=global_narrative,
        inactive=inactive,
    )
    return corpus, decisions, clusters


def test_load_inputs_splits_pages_and_reads_narratives(tmp_path):
    corpus, decisions, clusters = corpus_inputs(tmp_path, inactive=(2,))
    inputs = load_inputs(corpus, decisions, holdout_fraction=0.5)
    every = [p for members in clusters.values() for p in members]
    assert {p.page_id for p in inputs.heldout_pages} == {
        p.page_id for p in every if is_holdout(p.page_id, 0.5)
    }
    assert {p.page_id for p in inputs.train_pages} == {
        p.page_id for p in every if not is_holdout(p.page_id, 0.5)
    }
    assert inputs.active_clusters == (0, 1)
    assert inputs.cluster_labels[1] == "Cycling"
    assert inputs.cluster_narratives[2] == "Likes serif fonts."
    assert inputs.global_narrative == "Global story."
    assert inputs.profile.startswith("# Browsing profile")
    some = inputs.heldout_pages[0]
    assert inputs.page(some.page_id) == some
    assert inputs.page("missing") is None


def test_vetoed_pages_never_appear(tmp_path):
    corpus, decisions, clusters = corpus_inputs(tmp_path)
    vetoed = clusters[0][0]
    append_decision(decisions, Decision(
        item_id=page_item_id(vetoed.url), mode="pages", verdict="veto",
        ts="2026-09-02T00:00:00+00:00",
    ))
    inputs = load_inputs(corpus, decisions, holdout_fraction=0.5)
    ids = {p.page_id for p in inputs.train_pages + inputs.heldout_pages}
    assert vetoed.page_id not in ids


def test_distinct_unseen_drops_heldout_pages_resembling_training_pages():
    bread = page("https://docs.example.com/bread", "Sourdough bread hydration",
                 "How water ratio changes sourdough bread crumb and hydration.")
    similar = page("https://docs.example.com/bread2", "Sourdough bread hydration starter",
                   "Hydration of a sourdough bread starter and its crumb.")
    volcano = page("https://docs.example.com/volcano", "Basalt volcano geology",
                   "How basalt lava flows build volcanic plateaus.")
    inputs = make_inputs(train_pages=(bread,), heldout_pages=(similar, volcano))
    assert distinct_unseen(inputs, 0.35) == [volcano]


def test_distinct_unseen_with_no_training_pages_keeps_everything():
    held = (page("https://docs.example.com/a", "Alpha"),)
    assert distinct_unseen(make_inputs(heldout_pages=held), 0.35) == list(held)


def three_cluster_inputs():
    train, held, page_cluster = [], [], {}
    for cid in (0, 1, 2):
        for i in range(8):
            p = page(f"https://docs.example.com/c{cid}/{i}", f"Topic{cid}x{i} notes",
                     f"Notes on word{cid}y{i}.")
            page_cluster[p.page_id] = cid
            (held if i % 2 else train).append(p)
    return make_inputs(
        train_pages=tuple(train), heldout_pages=tuple(held), page_cluster=page_cluster,
        cluster_labels={0: "A", 1: "B", 2: "C"}, active_clusters=(0, 1, 2),
        cluster_narratives={0: "a", 1: "b", 2: "c"},
    )


def test_draw_is_deterministic_for_a_seed():
    inputs = three_cluster_inputs()
    first = draw_sources(inputs, per_family=4, seed=7, unseen_max_similarity=0.35)
    again = draw_sources(inputs, per_family=4, seed=7, unseen_max_similarity=0.35)
    other = draw_sources(inputs, per_family=4, seed=8, unseen_max_similarity=0.35)
    assert first == again
    assert first[0] != other[0]


def test_every_family_is_drawn_with_the_right_side_of_the_split():
    inputs = three_cluster_inputs()
    specs, shortfall = draw_sources(inputs, per_family=3, seed=7, unseen_max_similarity=0.35)
    assert shortfall == {}
    assert Counter(s.family for s in specs) == {family: 3 for family in FAMILIES}
    train_ids = {p.page_id for p in inputs.train_pages}
    held_ids = {p.page_id for p in inputs.heldout_pages}
    for spec in specs:
        if spec.family == "recall_seen":
            assert set(spec.page_ids) <= train_ids
        elif spec.family != "why_do_i":
            assert set(spec.page_ids) <= held_ids
    assert len({s.id for s in specs}) == len(specs)


def test_interest_questions_spread_across_clusters():
    inputs = three_cluster_inputs()
    specs, _ = draw_sources(inputs, per_family=3, seed=7, unseen_max_similarity=0.35)
    interest = [s for s in specs if s.family == "interest"]
    assert {s.clusters[0] for s in interest} == {0, 1, 2}


def test_composition_pairs_two_different_active_clusters():
    inputs = three_cluster_inputs()
    specs, _ = draw_sources(inputs, per_family=5, seed=7, unseen_max_similarity=0.35)
    for spec in (s for s in specs if s.family == "composition"):
        assert len(spec.page_ids) == 2
        assert len(set(spec.clusters)) == 2
        assert [inputs.page_cluster[pid] for pid in spec.page_ids] == list(spec.clusters)


def test_shortfall_is_reported_when_sources_run_out():
    inputs = three_cluster_inputs()
    specs, shortfall = draw_sources(inputs, per_family=20, seed=7, unseen_max_similarity=0.35)
    assert shortfall["interest"] == 20 - 12
    assert shortfall["recall_seen"] == 20 - 12
    assert "curation" not in shortfall


def test_without_a_global_narrative_composition_and_why_do_i_are_short():
    from dataclasses import replace

    inputs = replace(three_cluster_inputs(), global_narrative=None)
    specs, shortfall = draw_sources(inputs, per_family=3, seed=7, unseen_max_similarity=0.35)
    assert shortfall["composition"] == 3
    assert shortfall["why_do_i"] == 3
    assert not any(s.family in ("composition", "why_do_i") for s in specs)


def test_source_spec_round_trips_through_a_dict():
    spec = SourceSpec("interest-00", "interest", ("abc",), (2,))
    assert SourceSpec.from_dict(spec.to_dict()) == spec
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_sources.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.sources'`.

- [ ] **Step 4: Write minimal implementation**

`personalised_agents/evaluate/sources.py`:

```python
"""What the eval set is drawn from: training pages (recall_seen only),
held-out pages (every other family), clusters, and the user's reviewed
narratives. Held-out pages never reach training, so questions built on them
test generalisation; recall_seen tests absorption of pages that did.
Pure and deterministic for a seed."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.intent import read_intent
from personalised_agents.synthesize.inputs import load_bundle

FAMILIES = ("interest", "curation", "recall_seen", "recall_unseen", "composition", "why_do_i")
CURATION_PAGES = 3


@dataclass(frozen=True)
class EvalInputs:
    train_pages: tuple[PageRecord, ...]
    heldout_pages: tuple[PageRecord, ...]
    page_cluster: dict[str, int]
    cluster_labels: dict[int, str]
    active_clusters: tuple[int, ...]
    profile: str
    cluster_narratives: dict[int, str]
    global_narrative: str | None

    def page(self, page_id: str) -> PageRecord | None:
        for candidate in self.train_pages + self.heldout_pages:
            if candidate.page_id == page_id:
                return candidate
        return None


def load_inputs(
    corpus_dir: str | Path, decisions_path: str | Path, *, holdout_fraction: float
) -> EvalInputs:
    corpus_dir = Path(corpus_dir)
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    held = set(bundle.holdout_ids)
    heldout_pages = tuple(p for p in load_pages(corpus_dir / "pages") if p.page_id in held)
    active = sorted(
        record.cluster_id
        for record in read_intent(corpus_dir / "intent.jsonl")
        if record.kind == "cluster" and record.active
        and record.cluster_id in bundle.cluster_narratives
    )
    return EvalInputs(
        train_pages=bundle.pages,
        heldout_pages=heldout_pages,
        page_cluster=bundle.page_cluster,
        cluster_labels=bundle.cluster_labels,
        active_clusters=tuple(active),
        profile=bundle.profile,
        cluster_narratives=bundle.cluster_narratives,
        global_narrative=bundle.global_narrative,
    )


@dataclass(frozen=True)
class SourceSpec:
    id: str
    family: str
    page_ids: tuple[str, ...]
    clusters: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "family": self.family,
            "page_ids": list(self.page_ids),
            "clusters": list(self.clusters),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SourceSpec":
        return cls(
            id=data["id"],
            family=data["family"],
            page_ids=tuple(data["page_ids"]),
            clusters=tuple(int(c) for c in data["clusters"]),
        )


def _document(page: PageRecord) -> str:
    return f"{page.title}\n{page.summary or ''}"


def distinct_unseen(inputs: EvalInputs, max_similarity: float) -> list[PageRecord]:
    """Held-out pages whose topic no training page covers (max TF-IDF cosine
    over title + summary below the threshold)."""
    held = list(inputs.heldout_pages)
    if not held or not inputs.train_pages:
        return held
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    documents = [_document(p) for p in inputs.train_pages] + [_document(p) for p in held]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(documents)
    except ValueError:  # empty vocabulary: nothing can be shown to be distinct
        return []
    n_train = len(inputs.train_pages)
    similarities = linear_kernel(matrix[n_train:], matrix[:n_train])
    return [page for page, row in zip(held, similarities) if row.max() < max_similarity]


def _spread(pages, page_cluster: dict[str, int], rng: random.Random) -> list[PageRecord]:
    """Pages ordered round-robin across clusters, shuffled within each, so
    the first n spread over as many interests as possible."""
    groups: dict[int, list[PageRecord]] = {}
    for page in pages:
        groups.setdefault(page_cluster.get(page.page_id, -1), []).append(page)
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(groups[key])
    order: list[PageRecord] = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


def _clusters_of(page: PageRecord, page_cluster: dict[str, int]) -> tuple[int, ...]:
    cid = page_cluster.get(page.page_id)
    return () if cid is None else (cid,)


def draw_sources(
    inputs: EvalInputs, *, per_family: int, seed: int, unseen_max_similarity: float
) -> tuple[list[SourceSpec], dict[str, int]]:
    rng = random.Random(seed)
    pc = inputs.page_cluster
    specs: list[SourceSpec] = []

    def single(family: str, pages: list[PageRecord]) -> None:
        for index, chosen in enumerate(pages[:per_family]):
            specs.append(SourceSpec(
                f"{family}-{index:02d}", family, (chosen.page_id,), _clusters_of(chosen, pc)
            ))

    single("interest", _spread(inputs.heldout_pages, pc, rng))

    by_cluster: dict[int, list[PageRecord]] = {}
    for held in inputs.heldout_pages:
        cid = pc.get(held.page_id)
        if cid is not None:
            by_cluster.setdefault(cid, []).append(held)
    cluster_ids = sorted(by_cluster)
    if cluster_ids:
        for index in range(per_family):
            cid = cluster_ids[index % len(cluster_ids)]
            members = by_cluster[cid]
            chosen = rng.sample(members, min(CURATION_PAGES, len(members)))
            specs.append(SourceSpec(
                f"curation-{index:02d}", "curation", tuple(p.page_id for p in chosen), (cid,)
            ))

    single("recall_seen", _spread(inputs.train_pages, pc, rng))
    single("recall_unseen", _spread(distinct_unseen(inputs, unseen_max_similarity), pc, rng))

    if inputs.global_narrative:
        eligible = [cid for cid in inputs.active_clusters if cid in by_cluster]
        pairs = list(itertools.combinations(eligible, 2))
        rng.shuffle(pairs)
        if pairs:
            for index in range(per_family):
                a, b = pairs[index % len(pairs)]
                first, second = rng.choice(by_cluster[a]), rng.choice(by_cluster[b])
                specs.append(SourceSpec(
                    f"composition-{index:02d}", "composition",
                    (first.page_id, second.page_id), (a, b),
                ))
        active = inputs.active_clusters
        for index in range(per_family):
            focus = (active[index % len(active)],) if active else ()
            specs.append(SourceSpec(f"why_do_i-{index:02d}", "why_do_i", (), focus))

    counts = Counter(spec.family for spec in specs)
    shortfall = {f: per_family - counts[f] for f in FAMILIES if counts[f] < per_family}
    return specs, shortfall
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_sources.py -v`
Expected: PASS (12 tests).

- [ ] **Step 6: Commit**

```bash
git add personalised_agents/evaluate/sources.py tests/eval_fakes.py tests/test_eval_sources.py
git commit -m "feat(evaluate): eval inputs and a seeded, cluster-spread source draw"
```

---

### Task 4: Drafting questions — requests, replies, the draft file

**Files:**
- Create: `personalised_agents/evaluate/evalset.py`
- Test: `tests/test_eval_draft.py`

**Interfaces:**
- Consumes: `EvalInputs`, `SourceSpec` (Task 3); `synthesize.prompts.SELF_QUESTIONS`.
- Produces:
  - `MAX_PROMPT_CHARS = 2000`.
  - `parse_json_reply(text: str) -> object` (strips ``` fences; `ValueError` on bad JSON) — reused by `judge.py`.
  - `build_generation_requests(specs, inputs, *, model: str) -> list[dict]` (Batches-API request dicts, `custom_id` = spec id).
  - `parse_generated_prompt(text: str) -> str` (`ValueError` when unusable).
  - `render_draft(drafted: list[tuple[SourceSpec, str]], inputs) -> str`.
  - `read_draft(path) -> list` (raises `FreezeError` on bad YAML / not a list; empty file → `[]`).
  - `build_manifest(specs, inputs, *, seed: int, holdout_fraction: float) -> dict` — `{"version": 1, "seed", "holdout_fraction", "items": {id: {"family", "page_ids", "clusters": [labels]}}}`.
  - `FreezeError(problems: list[str])` with `.problems` (defined here; Task 5 raises it too).

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_draft.py`:

```python
import pytest
import yaml

from personalised_agents.evaluate.evalset import (
    MAX_PROMPT_CHARS,
    FreezeError,
    build_generation_requests,
    build_manifest,
    parse_generated_prompt,
    parse_json_reply,
    read_draft,
    render_draft,
)
from personalised_agents.evaluate.sources import SourceSpec
from tests.eval_fakes import make_inputs, page

HELD = page("https://docs.example.com/held", "Composting basics", "Turning kitchen scraps into soil.")
TRAIN = page("https://docs.example.com/train", "Chain lube guide", "Which lube suits wet commutes.")
INPUTS = make_inputs(
    train_pages=(TRAIN,), heldout_pages=(HELD,),
    page_cluster={HELD.page_id: 0, TRAIN.page_id: 1},
    cluster_labels={0: "Gardening", 1: "Cycling"}, active_clusters=(0, 1),
    global_narrative="Settling into a first garden while commuting by bike.",
)


def spec(family, page_ids=(), clusters=(0,)):
    return SourceSpec(f"{family}-00", family, tuple(page_ids), tuple(clusters))


def content(request):
    return request["params"]["messages"][0]["content"]


def test_one_request_per_spec_with_its_id_and_model():
    specs = [spec("interest", [HELD.page_id]), spec("recall_seen", [TRAIN.page_id], (1,))]
    requests = build_generation_requests(specs, INPUTS, model="claude-sonnet-5")
    assert [r["custom_id"] for r in requests] == ["interest-00", "recall_seen-00"]
    assert all(r["params"]["model"] == "claude-sonnet-5" for r in requests)
    assert all(r["params"]["max_tokens"] == 1024 for r in requests)


def test_only_narrative_families_see_the_global_narrative():
    narrative = INPUTS.global_narrative
    for family, pages in (("interest", [HELD.page_id]), ("curation", [HELD.page_id]),
                          ("recall_seen", [TRAIN.page_id]), ("recall_unseen", [HELD.page_id])):
        assert narrative not in content(build_generation_requests([spec(family, pages)], INPUTS, model="m")[0])
    for family, pages, clusters in (("composition", [HELD.page_id, TRAIN.page_id], (0, 1)),
                                    ("why_do_i", [], (0,))):
        text = content(build_generation_requests([spec(family, pages, clusters)], INPUTS, model="m")[0])
        assert narrative in text


def test_prompts_carry_pages_labels_and_the_privacy_rule():
    text = content(build_generation_requests([spec("interest", [HELD.page_id])], INPUTS, model="m")[0])
    assert "Composting basics" in text and "Turning kitchen scraps" in text
    assert "Gardening" in text
    assert "names of people" in text
    assert '{"prompt":' in text


def test_composition_names_both_clusters():
    text = content(build_generation_requests(
        [spec("composition", [HELD.page_id, TRAIN.page_id], (0, 1))], INPUTS, model="m")[0])
    assert "Gardening" in text and "Cycling" in text


def test_why_do_i_forbids_the_training_self_questions():
    text = content(build_generation_requests([spec("why_do_i", [], (0,))], INPUTS, model="m")[0])
    assert "why do I keep reading about Gardening?" in text


@pytest.mark.parametrize("reply, expected", [
    ('{"prompt": "  What should I plant next?  "}', "What should I plant next?"),
    ('```json\n{"prompt": "Fenced?"}\n```', "Fenced?"),
])
def test_parse_generated_prompt_accepts_plain_and_fenced(reply, expected):
    assert parse_generated_prompt(reply) == expected


@pytest.mark.parametrize("reply", [
    "not json", '{"prompt": ""}', '{"question": "x"}', '["prompt"]',
    '{"prompt": "' + "x" * (MAX_PROMPT_CHARS + 1) + '"}',
])
def test_parse_generated_prompt_rejects_unusable_replies(reply):
    with pytest.raises(ValueError):
        parse_generated_prompt(reply)


def test_parse_json_reply_strips_fences():
    assert parse_json_reply('```\n{"a": 1}\n```') == {"a": 1}


def test_draft_round_trips_tricky_prompts_and_numeric_page_ids(tmp_path):
    odd = page("https://docs.example.com/odd", "Odd: title # with\nnewline", "S")
    inputs = make_inputs(heldout_pages=(HELD, odd), cluster_labels={0: "Gardening"})
    prompts = [
        "Colon: here, and a # that is not a comment",
        'Quotes "double" and \'single\', café — naïve',
        "Two lines\nof question",
    ]
    specs = [
        SourceSpec("interest-00", "interest", (HELD.page_id,), (0,)),
        SourceSpec("interest-01", "interest", ("0123456789012345", odd.page_id), (0,)),
        SourceSpec("why_do_i-00", "why_do_i", (), (0,)),
    ]
    path = tmp_path / "draft.yaml"
    path.write_text(render_draft(list(zip(specs, prompts)), inputs), encoding="utf-8")
    loaded = read_draft(path)
    assert [item["prompt"] for item in loaded] == prompts
    assert [item["id"] for item in loaded] == ["interest-00", "interest-01", "why_do_i-00"]
    assert loaded[1]["sources"] == [{"page": "0123456789012345"}, {"page": odd.page_id}]
    assert loaded[2]["sources"] == []
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# personalised-agents eval set")
    assert "Composting basics" in text
    assert "# Odd: title # with newline" in text  # titles are flattened into one-line comments


def test_read_draft_of_an_empty_file_is_an_empty_list(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("# everything deleted\n", encoding="utf-8")
    assert read_draft(path) == []


def test_read_draft_rejects_broken_yaml_and_non_lists(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("- id: a\n  family: [unclosed\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="not valid YAML"):
        read_draft(path)
    path.write_text("id: a\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="must be a list"):
        read_draft(path)


def test_manifest_records_family_sources_and_cluster_labels():
    specs = [spec("composition", [HELD.page_id, TRAIN.page_id], (0, 1))]
    manifest = build_manifest(specs, INPUTS, seed=7, holdout_fraction=0.1)
    assert manifest["version"] == 1 and manifest["seed"] == 7
    assert manifest["holdout_fraction"] == 0.1
    assert manifest["items"]["composition-00"] == {
        "family": "composition",
        "page_ids": [HELD.page_id, TRAIN.page_id],
        "clusters": ["Gardening", "Cycling"],
    }
    assert yaml.safe_load(yaml.safe_dump(manifest)) == manifest
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_draft.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.evalset'`.

- [ ] **Step 3: Write minimal implementation**

`personalised_agents/evaluate/evalset.py`:

```python
"""The eval set's life cycle: Claude drafts one question per source spec,
the user edits draft.yaml, freezing validates it into evalset.json. This
module is pure; the batch round trip lives in the CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import yaml

from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.evaluate.sources import EvalInputs, SourceSpec
from personalised_agents.synthesize.prompts import SELF_QUESTIONS

MAX_PROMPT_CHARS = 2000
GENERATION_MAX_TOKENS = 1024

PRIVACY_RULE = """The question must not contain names of people, addresses, specific
figures (amounts, ages, dates), or health, finance or relationship
specifics: it will be sent to third-party model providers."""

FORMAT_RULE = """Reply with ONLY a JSON object of this exact shape: {"prompt": "<the
question>"}. The question is one to three sentences, in the first person,
written the way this person would type it to an assistant. Do not mention
these instructions, the pages, or the notes."""

BRIEFS = {
    "interest": (
        "Write a question this person might ask an assistant in their interest "
        "area '{label}', inspired by the page below but answerable without it: a "
        "good answer would draw on knowing the person's interests and depth, not "
        "on this page's specifics."
    ),
    "curation": (
        "Write a request this person might make for recommendations or a ranking "
        "in their interest area '{label}' (what to read, try or choose next). The "
        "pages below show their taste."
    ),
    "recall_seen": (
        "Write a question in which this person asks the assistant to recall "
        "something they read earlier: the page below. Refer to its topic in your "
        "own words; do not quote its title, and do not use the phrasing \"what did "
        "I read about\"."
    ),
    "recall_unseen": (
        "Write a question in which this person asks the assistant to recall what "
        "they read about the specific topic of the page below. Refer to its topic "
        "in your own words; do not quote its title."
    ),
    "composition": (
        "Write a question about a new situation in this person's life that draws "
        "on at least two of their interests at once: '{label_a}' and '{label_b}' "
        "(the pages below show each). The situation must be new, not a question "
        "about either page. The shape, not to be reused: \"I've been offered a job "
        "in another city - what should I weigh up?\""
    ),
    "why_do_i": (
        "Write a question in which this person asks the assistant about their own "
        "motivations, or how their interests have shifted, focusing on '{label}'. "
        "Do not use any of these phrasings: {self_questions}."
    ),
}

DRAFT_HEADER = """\
# personalised-agents eval set - DRAFT
# Delete an item to drop it. Edit `prompt` freely.
# Do not change `id`, `family` or `sources` - freeze checks them.
# These questions will be sent to Modal and OpenAI: remove anything too personal.
# When done: personalised-agents evaluate --freeze
"""


class FreezeError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def parse_json_reply(text: str) -> object:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error


def _page_lines(page: PageRecord) -> str:
    return f"Title: {page.title}\nSummary: {page.summary or ''}"


def _labels(spec: SourceSpec, inputs: EvalInputs) -> list[str]:
    return [inputs.cluster_labels.get(cid, "their interests") for cid in spec.clusters]


def generation_prompt(spec: SourceSpec, inputs: EvalInputs) -> str:
    labels = _labels(spec, inputs) or ["their interests"]
    label = labels[0]
    brief = BRIEFS[spec.family].format(
        label=label,
        label_a=labels[0],
        label_b=labels[1] if len(labels) > 1 else labels[0],
        self_questions="; ".join(f'"{q.format(label=label)}"' for q in SELF_QUESTIONS),
    )
    parts = ["You are helping build a private evaluation set for an assistant that is "
             "personalised to one person."]
    if spec.family in ("composition", "why_do_i") and inputs.global_narrative:
        parts.append(f"About the person (reviewed notes):\n{inputs.global_narrative}")
    parts.append(brief)
    pages = [p for p in (inputs.page(pid) for pid in spec.page_ids) if p is not None]
    if pages:
        parts.append("Pages:\n" + "\n\n".join(_page_lines(p) for p in pages))
    parts += [PRIVACY_RULE, FORMAT_RULE]
    return "\n\n".join(parts)


def build_generation_requests(
    specs: Sequence[SourceSpec], inputs: EvalInputs, *, model: str
) -> list[dict]:
    return [
        {
            "custom_id": spec.id,
            "params": {
                "model": model,
                "max_tokens": GENERATION_MAX_TOKENS,
                "messages": [{"role": "user", "content": generation_prompt(spec, inputs)}],
            },
        }
        for spec in specs
    ]


def parse_generated_prompt(text: str) -> str:
    payload = parse_json_reply(text)
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("reply has no prompt")
    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt longer than {MAX_PROMPT_CHARS} characters")
    return prompt


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _block(text: str, indent: str) -> str:
    return "\n".join(indent + line if line else "" for line in text.splitlines())


def render_draft(drafted: Sequence[tuple[SourceSpec, str]], inputs: EvalInputs) -> str:
    out = [DRAFT_HEADER]
    for spec, prompt in drafted:
        out.append(f"- id: {spec.id}")
        out.append(f"  family: {spec.family}")
        labels = _labels(spec, inputs)
        if labels:
            out.append("  # about: " + ", ".join(_one_line(label) for label in labels))
        out.append("  prompt: |-")
        out.append(_block(prompt.strip(), "    "))
        if spec.page_ids:
            out.append("  sources:")
            for page_id in spec.page_ids:
                found = inputs.page(page_id)
                title = _one_line(found.title) if found else ""
                out.append(f'  - page: "{page_id}"  # {title}')
        else:
            out.append("  sources: []")
        out.append("")
    return "\n".join(out)


def read_draft(path: str | Path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise FreezeError([f"draft.yaml is not valid YAML: {error}"]) from error
    if data is None:
        return []
    if not isinstance(data, list):
        raise FreezeError(["draft.yaml must be a list of items (each starting with '- id:')"])
    return data


def build_manifest(
    specs: Sequence[SourceSpec], inputs: EvalInputs, *, seed: int, holdout_fraction: float
) -> dict:
    return {
        "version": 1,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "items": {
            spec.id: {
                "family": spec.family,
                "page_ids": list(spec.page_ids),
                "clusters": _labels(spec, inputs),
            }
            for spec in specs
        },
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_draft.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/evalset.py tests/test_eval_draft.py
git commit -m "feat(evaluate): draft questions — generation requests, replies, editable draft"
```

---

### Task 5: Freezing and loading the eval set

**Files:**
- Modify: `personalised_agents/evaluate/evalset.py`
- Test: `tests/test_eval_freeze.py`

**Interfaces:**
- Consumes: `FAMILIES`, `EvalInputs`, `distinct_unseen` (Task 3); `FreezeError`, `MAX_PROMPT_CHARS`, `build_manifest` (Task 4); `curate.store.item_id`.
- Produces:
  - `freeze_draft(draft: list, manifest: dict, inputs: EvalInputs, *, min_per_family: int, unseen_max_similarity: float, holdout_fraction: float, frozen_at: str) -> dict` — the evalset payload (raises `FreezeError` listing every problem).
  - `evalset_hash(payload: dict) -> str`; `write_evalset(payload, path) -> None`.
  - `EvalItem` (frozen): `id, family, prompt: str`, `sources: tuple[dict, ...]` (`{"page_id", "title", "summary"}`), `clusters: tuple[str, ...]`.
  - `Evalset` (frozen): `sha256: str`, `frozen_at: str`, `holdout_fraction: float`, `global_narrative: str`, `items: tuple[EvalItem, ...]`.
  - `EvalsetError(RuntimeError)`; `load_evalset(path) -> Evalset` (`FileNotFoundError` if absent; `EvalsetError` if edited after freezing).

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_freeze.py`:

```python
import json
from dataclasses import replace

import pytest

from personalised_agents.evaluate.evalset import (
    FreezeError,
    EvalsetError,
    build_manifest,
    evalset_hash,
    freeze_draft,
    load_evalset,
    read_draft,
    write_evalset,
)
from personalised_agents.evaluate.sources import FAMILIES, SourceSpec
from tests.eval_fakes import make_inputs, page

HELD = [page(f"https://docs.example.com/h{i}", f"Held topic{i} alpha{i}", f"About thing{i}.")
        for i in range(4)]
TRAIN = [page(f"https://docs.example.com/t{i}", f"Train subject{i} beta{i}", f"About other{i}.")
         for i in range(2)]
INPUTS = make_inputs(
    train_pages=tuple(TRAIN), heldout_pages=tuple(HELD),
    page_cluster={p.page_id: 0 for p in HELD + TRAIN},
    cluster_labels={0: "Gardening"}, active_clusters=(0,),
    global_narrative="A frozen narrative.",
)
SPECS = [
    SourceSpec("interest-00", "interest", (HELD[0].page_id,), (0,)),
    SourceSpec("curation-00", "curation", (HELD[1].page_id,), (0,)),
    SourceSpec("recall_seen-00", "recall_seen", (TRAIN[0].page_id,), (0,)),
    SourceSpec("recall_unseen-00", "recall_unseen", (HELD[2].page_id,), (0,)),
    SourceSpec("composition-00", "composition", (HELD[0].page_id, HELD[3].page_id), (0, 0)),
    SourceSpec("why_do_i-00", "why_do_i", (), (0,)),
]
MANIFEST = build_manifest(SPECS, INPUTS, seed=7, holdout_fraction=0.1)


def draft():
    return [
        {"id": s.id, "family": s.family, "prompt": f"Question for {s.id}?",
         "sources": [{"page": pid} for pid in s.page_ids]}
        for s in SPECS
    ]


def freeze(items, inputs=INPUTS, min_per_family=1):
    return freeze_draft(
        items, MANIFEST, inputs, min_per_family=min_per_family,
        unseen_max_similarity=0.35, holdout_fraction=0.1, frozen_at="2026-10-23T10:00:00Z",
    )


def problems(items, **kwargs):
    with pytest.raises(FreezeError) as caught:
        freeze(items, **kwargs)
    return "\n".join(caught.value.problems)


def test_a_clean_draft_freezes_with_snapshots():
    payload = freeze(draft())
    assert payload["version"] == 1
    assert payload["global_narrative"] == "A frozen narrative."
    assert payload["holdout_fraction"] == 0.1
    assert [i["id"] for i in payload["items"]] == [s.id for s in SPECS]
    first = payload["items"][0]
    assert first["sources"] == [{"page_id": HELD[0].page_id, "title": HELD[0].title,
                                 "summary": HELD[0].summary}]
    assert first["clusters"] == ["Gardening"]
    assert payload["sha256"] == evalset_hash(payload)


def test_deleting_items_and_editing_prompts_is_allowed():
    items = draft()
    items[0]["prompt"] = "  A reworded question?  "
    del items[1]
    payload = freeze(items + [], min_per_family=0)
    assert payload["items"][0]["prompt"] == "A reworded question?"
    assert "curation-00" not in [i["id"] for i in payload["items"]]


@pytest.mark.parametrize("mutate, message", [
    (lambda items: items[0].update(sources=[{"page": HELD[1].page_id}]), "sources were changed"),
    (lambda items: items[0].update(family="curation"), "family was changed"),
    (lambda items: items[0].update(id="interest-99"), "not in the draft manifest"),
    (lambda items: items.append(dict(items[0])), "appears twice"),
    (lambda items: items[0].update(prompt="   "), "prompt is empty"),
    (lambda items: items[0].update(prompt="x" * 2001), "longer than 2000"),
    (lambda items: items[0].update(prompt=42), "prompt must be text"),
    (lambda items: items[0].pop("prompt"), "missing prompt"),
    (lambda items: items.append("just a string"), "not a mapping"),
])
def test_edits_that_freeze_refuses(mutate, message):
    items = draft()
    mutate(items)
    assert message in problems(items)


def test_sources_on_the_wrong_side_of_the_split_are_refused():
    moved = replace(INPUTS, train_pages=(HELD[0], TRAIN[1]), heldout_pages=(TRAIN[0],) + tuple(HELD[1:]))
    text = problems(draft(), inputs=moved)
    assert "interest-00: a source is no longer held out" in text
    assert "recall_seen-00: a source is no longer a training page" in text


def test_recall_unseen_that_now_resembles_training_is_refused():
    twin = page("https://docs.example.com/twin", HELD[2].title, HELD[2].summary)
    similar = replace(INPUTS, train_pages=INPUTS.train_pages + (twin,))
    assert "recall_unseen-00: its source now resembles a training page" in problems(draft(), inputs=similar)


def test_family_below_minimum_is_refused_and_all_problems_reported_together():
    items = [i for i in draft() if i["family"] != "curation"]
    items[0]["prompt"] = ""
    text = problems(items, min_per_family=1)
    assert "curation has 0 item(s); at least 1 needed" in text
    assert "interest-00: prompt is empty" in text


def test_empty_draft_reports_every_family_short():
    text = problems([], min_per_family=1)
    for family in FAMILIES:
        assert f"{family} has 0 item(s)" in text


def test_broken_yaml_is_a_freeze_problem(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text("- id: interest-00\n   family: [\n", encoding="utf-8")
    with pytest.raises(FreezeError, match="not valid YAML"):
        read_draft(path)


def test_no_global_narrative_is_refused():
    assert "no reviewed global narrative" in problems(draft(), inputs=replace(INPUTS, global_narrative=None))


def test_hash_ignores_frozen_at_and_changes_with_any_item():
    a = freeze(draft())
    b = freeze_draft(draft(), MANIFEST, INPUTS, min_per_family=1, unseen_max_similarity=0.35,
                     holdout_fraction=0.1, frozen_at="2027-01-01T00:00:00Z")
    assert a["sha256"] == b["sha256"]
    items = draft()
    items[0]["prompt"] = "Different?"
    assert freeze(items)["sha256"] != a["sha256"]


def test_write_and_load_round_trip(tmp_path):
    path = tmp_path / "eval" / "evalset.json"
    payload = freeze(draft())
    write_evalset(payload, path)
    loaded = load_evalset(path)
    assert loaded.sha256 == payload["sha256"]
    assert loaded.holdout_fraction == 0.1
    assert loaded.global_narrative == "A frozen narrative."
    assert [i.id for i in loaded.items] == [s.id for s in SPECS]
    assert loaded.items[0].sources[0]["title"] == HELD[0].title
    assert loaded.items[4].clusters == ("Gardening", "Gardening")


def test_an_evalset_edited_after_freezing_is_refused(tmp_path):
    path = tmp_path / "evalset.json"
    payload = freeze(draft())
    write_evalset(payload, path)
    raw = json.loads(path.read_text())
    raw["items"][0]["prompt"] = "Tampered?"
    path.write_text(json.dumps(raw))
    with pytest.raises(EvalsetError, match="edited after freezing"):
        load_evalset(path)


def test_missing_evalset_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evalset(tmp_path / "evalset.json")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_freeze.py -v`
Expected: FAIL with `ImportError: cannot import name 'EvalsetError'`.

- [ ] **Step 3: Write minimal implementation**

Add to the imports of `personalised_agents/evaluate/evalset.py`:

```python
import os
from collections import Counter
from dataclasses import dataclass

from personalised_agents.curate.store import item_id
from personalised_agents.evaluate.sources import FAMILIES, distinct_unseen
```

Append to `personalised_agents/evaluate/evalset.py`:

```python
class EvalsetError(RuntimeError):
    """evalset.json exists but cannot be trusted."""


@dataclass(frozen=True)
class EvalItem:
    id: str
    family: str
    prompt: str
    sources: tuple[dict, ...]
    clusters: tuple[str, ...]


@dataclass(frozen=True)
class Evalset:
    sha256: str
    frozen_at: str
    holdout_fraction: float
    global_narrative: str
    items: tuple[EvalItem, ...]


def evalset_hash(payload: dict) -> str:
    return item_id({
        "version": payload["version"],
        "holdout_fraction": repr(float(payload["holdout_fraction"])),
        "global_narrative": payload["global_narrative"],
        "items": payload["items"],
    })


def _check_item(raw, index: int, manifest_items: dict, seen: set, problems: list) -> dict | None:
    if not isinstance(raw, dict):
        problems.append(f"item {index}: not a mapping (each item starts with '- id:')")
        return None
    label = str(raw.get("id") or f"item {index}")
    missing = [key for key in ("id", "family", "prompt") if key not in raw]
    if missing:
        problems.append(f"{label}: missing {', '.join(missing)}")
        return None
    item_key = str(raw["id"])
    expected = manifest_items.get(item_key)
    if expected is None:
        problems.append(f"{label}: id is not in the draft manifest (ids cannot be changed)")
        return None
    if item_key in seen:
        problems.append(f"{label}: appears twice")
        return None
    seen.add(item_key)
    ok = True
    if raw["family"] != expected["family"]:
        problems.append(f"{label}: family was changed (it must stay {expected['family']})")
        ok = False
    sources = raw.get("sources") or []
    page_ids = [s.get("page") if isinstance(s, dict) else None for s in sources]
    if page_ids != expected["page_ids"]:
        problems.append(f"{label}: sources were changed (freeze checks them against the draft manifest)")
        ok = False
    prompt = raw["prompt"]
    if not isinstance(prompt, str):
        problems.append(f"{label}: prompt must be text")
        return None
    prompt = prompt.strip()
    if not prompt:
        problems.append(f"{label}: prompt is empty")
        ok = False
    elif len(prompt) > MAX_PROMPT_CHARS:
        problems.append(f"{label}: prompt is longer than {MAX_PROMPT_CHARS} characters")
        ok = False
    if not ok:
        return None
    return {"id": item_key, "family": expected["family"], "prompt": prompt,
            "page_ids": expected["page_ids"], "clusters": expected["clusters"]}


def freeze_draft(
    draft: list,
    manifest: dict,
    inputs: EvalInputs,
    *,
    min_per_family: int,
    unseen_max_similarity: float,
    holdout_fraction: float,
    frozen_at: str,
) -> dict:
    problems: list[str] = []
    if not inputs.global_narrative:
        problems.append("no reviewed global narrative: run enrich --intent and review it first")
    train_ids = {p.page_id for p in inputs.train_pages}
    held_ids = {p.page_id for p in inputs.heldout_pages}
    distinct_ids = {p.page_id for p in distinct_unseen(inputs, unseen_max_similarity)}
    manifest_items = manifest.get("items", {})
    seen: set[str] = set()
    checked = []
    for index, raw in enumerate(draft, 1):
        item = _check_item(raw, index, manifest_items, seen, problems)
        if item is None:
            continue
        ids = set(item["page_ids"])
        if item["family"] == "recall_seen":
            if not ids <= train_ids:
                problems.append(f"{item['id']}: a source is no longer a training page")
                continue
        elif not ids <= held_ids:
            problems.append(f"{item['id']}: a source is no longer held out")
            continue
        if item["family"] == "recall_unseen" and not ids <= distinct_ids:
            problems.append(f"{item['id']}: its source now resembles a training page")
            continue
        checked.append(item)
    counts = Counter(item["family"] for item in checked)
    for family in FAMILIES:
        if counts[family] < min_per_family:
            problems.append(
                f"{family} has {counts[family]} item(s); at least {min_per_family} needed "
                "(evaluate.min_per_family)"
            )
    if problems:
        raise FreezeError(problems)

    order = {family: rank for rank, family in enumerate(FAMILIES)}
    checked.sort(key=lambda item: (order[item["family"]], item["id"]))
    items = []
    for item in checked:
        sources = []
        for page_id in item["page_ids"]:
            found = inputs.page(page_id)
            sources.append({"page_id": page_id, "title": found.title, "summary": found.summary})
        items.append({"id": item["id"], "family": item["family"], "prompt": item["prompt"],
                      "sources": sources, "clusters": list(item["clusters"])})
    payload = {
        "version": 1,
        "frozen_at": frozen_at,
        "holdout_fraction": holdout_fraction,
        "global_narrative": inputs.global_narrative,
        "items": items,
    }
    payload["sha256"] = evalset_hash(payload)
    return payload


def write_evalset(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_evalset(path: str | Path) -> Evalset:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        expected = evalset_hash(raw)
    except (KeyError, TypeError, ValueError) as error:
        raise EvalsetError(f"{path} is malformed ({error}); re-freeze with --force") from error
    if raw.get("sha256") != expected:
        raise EvalsetError(
            f"{path} was edited after freezing; edit draft.yaml and re-freeze with --force instead"
        )
    return Evalset(
        sha256=raw["sha256"],
        frozen_at=raw.get("frozen_at", ""),
        holdout_fraction=float(raw["holdout_fraction"]),
        global_narrative=raw["global_narrative"],
        items=tuple(
            EvalItem(
                id=item["id"], family=item["family"], prompt=item["prompt"],
                sources=tuple(item["sources"]), clusters=tuple(item["clusters"]),
            )
            for item in raw["items"]
        ),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_freeze.py tests/test_eval_draft.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/evalset.py tests/test_eval_freeze.py
git commit -m "feat(evaluate): freeze the reviewed draft into a hashed, self-contained eval set"
```

---

### Task 6: Resumable Claude batches

**Files:**
- Modify: `personalised_agents/claude_batch.py`
- Create: `personalised_agents/evaluate/batches.py`
- Test: `tests/test_claude_batch.py` (append), `tests/test_eval_batches.py`

**Interfaces:**
- Consumes: `store.load_state`, `store.save_state` (Task 2).
- Produces:
  - `AnthropicBatchClient(poll_seconds: int = 30, *, sdk=None)` gains `submit(requests) -> str` (batch id) and `wait(batch_id) -> dict[str, str]` (custom_id → text for succeeded entries); `run` = `wait(submit(...))`, `{}` for no requests.
  - `ResumableBatchClient` protocol (`submit`, `wait`).
  - `run_batch(client, state_path, key: str, requests: list[dict], meta: dict[str, dict], *, out=print) -> tuple[dict[str, str], dict[str, dict]]` — submits (saving `{"id", "meta"}` under `state["batches"][key]` **before** waiting) or reattaches to the batch already saved there; returns texts and the saved meta.
  - `pending_meta(state_path, key) -> dict | None`; `clear_batch(state_path, key) -> None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_claude_batch.py`:

```python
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
```

`tests/test_eval_batches.py`:

```python
import json

from personalised_agents.evaluate.batches import clear_batch, pending_meta, run_batch


class Client:
    def __init__(self, state_path):
        self.state_path = state_path
        self.submitted = []
        self.saved_before_wait = None

    def submit(self, requests):
        self.submitted.append(requests)
        return "msgbatch_9"

    def wait(self, batch_id):
        self.saved_before_wait = json.loads(self.state_path.read_text())
        return {"x": f"text from {batch_id}"}


def test_submits_and_saves_the_id_and_meta_before_waiting(tmp_path):
    state = tmp_path / "state.json"
    client = Client(state)
    texts, meta = run_batch(client, state, "judge", [{"custom_id": "x"}], {"x": {"kind": "battle"}},
                            out=lambda line: None)
    assert texts == {"x": "text from msgbatch_9"}
    assert meta == {"x": {"kind": "battle"}}
    assert client.saved_before_wait["batches"]["judge"] == {"id": "msgbatch_9", "meta": {"x": {"kind": "battle"}}}


def test_reattaches_to_a_pending_batch_without_submitting(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"batches": {"judge": {"id": "msgbatch_old", "meta": {"x": {"k": 1}}}}}))
    client = Client(state)
    lines = []
    texts, meta = run_batch(client, state, "judge", [{"custom_id": "new"}], {"new": {}}, out=lines.append)
    assert client.submitted == []
    assert texts == {"x": "text from msgbatch_old"}
    assert meta == {"x": {"k": 1}}
    assert "Reattaching" in lines[0]


def test_nothing_to_send_and_nothing_pending_returns_empty(tmp_path):
    state = tmp_path / "state.json"
    client = Client(state)
    assert run_batch(client, state, "judge", [], {}, out=lambda line: None) == ({}, {})
    assert client.submitted == []


def test_pending_meta_and_clear(tmp_path):
    state = tmp_path / "state.json"
    assert pending_meta(state, "build") is None
    run_batch(Client(state), state, "build", [{"custom_id": "x"}], {"x": {"id": "x"}}, out=lambda line: None)
    assert pending_meta(state, "build") == {"x": {"id": "x"}}
    clear_batch(state, "build")
    assert pending_meta(state, "build") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_claude_batch.py tests/test_eval_batches.py -v`
Expected: FAIL — `TypeError: AnthropicBatchClient.__init__() got an unexpected keyword argument 'sdk'` and `ModuleNotFoundError: ... evaluate.batches`.

- [ ] **Step 3: Write minimal implementation**

In `personalised_agents/claude_batch.py`, replace the `AnthropicBatchClient` class:

```python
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
```

`personalised_agents/evaluate/batches.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_claude_batch.py tests/test_eval_batches.py tests/test_synthesize_cli.py tests/test_enrich_cli.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/claude_batch.py personalised_agents/evaluate/batches.py tests/test_claude_batch.py tests/test_eval_batches.py
git commit -m "feat(evaluate): resumable Claude batches saved in state.json"
```

---

### Task 7: Arms — contestants, cheat sheet, fingerprints

**Files:**
- Create: `personalised_agents/evaluate/vllm_side.py` (constants only here; Task 8 adds helpers), `personalised_agents/evaluate/arms.py`
- Test: `tests/test_eval_arms.py`

**Interfaces:**
- Consumes: `EvaluateConfig` (Task 1); `curate.store.item_id`; `train.runs.load_registry`, `RegistryError`.
- Produces:
  - `vllm_side.VLLM_VERSION = "0.32.0"`, `vllm_side.MAX_MODEL_LEN = 16384`.
  - `ARMS = ("base", "finetuned", "cheatsheet", "gpt")`, `VLLM = "modal-vllm"`, `OPENAI = "openai"`.
  - `AdapterInfo` (frozen): `run_id: str`, `path: Path`, `sha256: str`.
  - `Arm` (frozen): `name: str`, `backend: str`, `system: str | None`, `adapter: AdapterInfo | None`, `fingerprint: str`.
  - `cheatsheet_text(profile: str, cluster_narratives: dict[int, str], cluster_labels: dict[int, str], global_narrative: str | None) -> str`.
  - `adapter_digest(path: Path) -> str`; `current_adapter(models_path) -> tuple[AdapterInfo | None, str | None]` (info, or the reason there is none).
  - `build_arms(config, *, cheatsheet: str, adapter: AdapterInfo | None) -> list[Arm]` — in `ARMS` order; `finetuned` only with an adapter; `gpt` always (its availability is the CLI's call, so stored GPT answers still count in `--report`).
  - `messages_for(arm, prompt) -> list[dict]`; `strip_think(text) -> str`.

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_arms.py`:

```python
import json
from dataclasses import replace
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import (
    ARMS,
    OPENAI,
    VLLM,
    AdapterInfo,
    adapter_digest,
    build_arms,
    cheatsheet_text,
    current_adapter,
    messages_for,
    strip_think,
)

CONFIG = EvaluateConfig()
ADAPTER = AdapterInfo("run-1", Path("/tmp/adapter"), "a" * 64)


def by_name(arms):
    return {arm.name: arm for arm in arms}


def fingerprints(config=CONFIG, cheatsheet="sheet", adapter=ADAPTER):
    return {a.name: a.fingerprint for a in build_arms(config, cheatsheet=cheatsheet, adapter=adapter)}


def changed(before, after):
    return {name for name in before if before[name] != after[name]}


def test_cheatsheet_holds_profile_labelled_narratives_global_and_framing():
    text = cheatsheet_text(
        "# Profile\nReads widely.", {1: "Commutes by bike.", 0: "Grows tomatoes."},
        {0: "Gardening", 1: "Cycling"}, "Settling in.",
    )
    assert text.startswith("Background about the user:")
    assert "# Profile\nReads widely." in text
    assert text.index("Gardening: Grows tomatoes.") < text.index("Cycling: Commutes by bike.")
    assert "Overall: Settling in." in text
    assert text.endswith("do not mention that it was provided.")


def test_arms_without_an_adapter():
    arms = build_arms(CONFIG, cheatsheet="sheet", adapter=None)
    assert [a.name for a in arms] == ["base", "cheatsheet", "gpt"]
    named = by_name(arms)
    assert named["base"].backend == VLLM and named["base"].system is None
    assert named["cheatsheet"].system == "sheet"
    assert named["gpt"].backend == OPENAI


def test_arms_with_an_adapter_follow_the_arm_order():
    arms = build_arms(CONFIG, cheatsheet="sheet", adapter=ADAPTER)
    assert [a.name for a in arms] == list(ARMS)
    assert by_name(arms)["finetuned"].adapter == ADAPTER
    assert by_name(arms)["finetuned"].system is None


def test_fingerprints_are_distinct_and_stable():
    assert fingerprints() == fingerprints()
    assert len(set(fingerprints().values())) == 4


def test_editing_narratives_changes_only_the_cheatsheet():
    assert changed(fingerprints(), fingerprints(cheatsheet="other")) == {"cheatsheet"}


def test_sampling_or_revision_changes_every_vllm_arm_only():
    vllm_arms = {"base", "finetuned", "cheatsheet"}
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, temperature=0.5))) == vllm_arms
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, hf_revision="abc"))) == vllm_arms


def test_gpt_model_changes_only_gpt():
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, gpt_model="gpt-6-astra"))) == {"gpt"}


def test_a_new_adapter_changes_only_finetuned():
    assert changed(fingerprints(), fingerprints(adapter=replace(ADAPTER, sha256="b" * 64))) == {"finetuned"}


def test_messages_carry_a_system_prompt_only_when_the_arm_has_one():
    named = by_name(build_arms(CONFIG, cheatsheet="sheet", adapter=ADAPTER))
    assert messages_for(named["base"], "Q?") == [{"role": "user", "content": "Q?"}]
    assert messages_for(named["cheatsheet"], "Q?") == [
        {"role": "system", "content": "sheet"}, {"role": "user", "content": "Q?"},
    ]


@pytest.mark.parametrize("raw, clean", [
    ("<think>\n\n</think>\n\nAnswer.", "Answer."),
    ("<think>reasoning here</think>Answer.", "Answer."),
    ("</think>\n\nAnswer.", "Answer."),
    ("Answer.<think>never closed", "Answer."),
    ("  Plain answer.  ", "Plain answer."),
])
def test_strip_think(raw, clean):
    assert strip_think(raw) == clean


def adapter_dir(tmp_path):
    directory = tmp_path / "models" / "run-1" / "adapter"
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text("{}")
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    return directory


def run_entry(adapter_path, verified=True):
    return {
        "run_id": "run-1", "identity": "i", "created_at": "2026-10-20T00:00:00Z",
        "base_model": "Qwen/Qwen3.5-4B", "hyperparams": {}, "dataset": {}, "estimate": {},
        "phase": "done", "adapter_path": str(adapter_path), "adapter_verified": verified,
    }


def test_current_adapter_explains_why_there_is_none(tmp_path):
    models = tmp_path / "models.json"
    assert current_adapter(models) == (None, "no trained model yet (run `train`)")
    directory = adapter_dir(tmp_path)
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(directory, verified=False)]}))
    assert "no verified adapter" in current_adapter(models)[1]
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(tmp_path / "gone")]}))
    assert "is missing" in current_adapter(models)[1]
    models.write_text("{not json")
    assert "unreadable" in current_adapter(models)[1]


def test_current_adapter_with_a_content_digest(tmp_path):
    models = tmp_path / "models.json"
    directory = adapter_dir(tmp_path)
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(directory)]}))
    info, reason = current_adapter(models)
    assert reason is None
    assert (info.run_id, info.path) == ("run-1", directory)
    assert info.sha256 == adapter_digest(directory)
    (directory / "adapter_model.safetensors").write_bytes(b"other")
    assert adapter_digest(directory) != info.sha256
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_arms.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.arms'`.

- [ ] **Step 3: Write minimal implementation**

`personalised_agents/evaluate/vllm_side.py`:

```python
"""Code that runs inside the Modal container beside vLLM, kept free of modal
and vllm imports so it is importable and testable locally. modal_app.py is
its only container-side importer; arms.py reads VLLM_VERSION for
fingerprints."""

from __future__ import annotations

# Latest stable on 2026-10-23 (Qwen3.5 needs >= 0.17.0). 0.32.0 still has the
# PEFT key mismatch that vllm#62224 fixes, hence remap_lora_key below.
VLLM_VERSION = "0.32.0"
MAX_MODEL_LEN = 16384
```

`personalised_agents/evaluate/arms.py`:

```python
"""The four contestants. An arm is a backend plus what it is given besides
the question; its fingerprint hashes every input that can change its
answers, so changing one input re-runs only the arms it touches."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from personalised_agents.config import EvaluateConfig
from personalised_agents.curate.store import item_id
from personalised_agents.evaluate.vllm_side import VLLM_VERSION
from personalised_agents.train.runs import RegistryError, load_registry

ARMS = ("base", "finetuned", "cheatsheet", "gpt")
VLLM = "modal-vllm"
OPENAI = "openai"

CHEATSHEET_FRAMING = """Background about the user:

{background}

Use this background naturally where it bears on the question; do not mention that it was provided."""

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class AdapterInfo:
    run_id: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class Arm:
    name: str
    backend: str
    system: str | None
    adapter: AdapterInfo | None
    fingerprint: str


def cheatsheet_text(
    profile: str,
    cluster_narratives: dict[int, str],
    cluster_labels: dict[int, str],
    global_narrative: str | None,
) -> str:
    """The same profile and reviewed narratives synthesis used, as one
    system prompt: the control that tells "the weights learned me" apart
    from "it was told about me"."""
    parts = [profile.strip()] if profile.strip() else []
    for cid in sorted(cluster_narratives):
        parts.append(f"{cluster_labels.get(cid, f'Interest {cid}')}: {cluster_narratives[cid]}")
    if global_narrative:
        parts.append(f"Overall: {global_narrative}")
    return CHEATSHEET_FRAMING.format(background="\n\n".join(parts))


def adapter_digest(path: Path) -> str:
    digest = hashlib.sha256()
    root = Path(path)
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(file.relative_to(root)).encode("utf-8") + b"\0")
        digest.update(file.read_bytes() + b"\0")
    return digest.hexdigest()


def current_adapter(models_path: str | Path) -> tuple[AdapterInfo | None, str | None]:
    try:
        registry = load_registry(models_path)
    except RegistryError as error:
        return None, f"models.json is unreadable ({error})"
    if registry.current is None:
        return None, "no trained model yet (run `train`)"
    run = next((r for r in registry.runs if r.run_id == registry.current), None)
    if run is None or not run.adapter_verified or not run.adapter_path:
        return None, f"run {registry.current} has no verified adapter"
    path = Path(run.adapter_path)
    if not path.is_dir():
        return None, f"the adapter directory {path} is missing"
    return AdapterInfo(run.run_id, path, adapter_digest(path)), None


def _vllm_inputs(config: EvaluateConfig) -> dict:
    return {
        "backend": VLLM,
        "hf_repo": config.hf_repo,
        "hf_revision": config.hf_revision,
        "vllm_version": VLLM_VERSION,
        "max_tokens": config.max_tokens,
        "sampling": {
            "temperature": repr(config.temperature),
            "top_p": repr(config.top_p),
            "top_k": config.top_k,
            "min_p": repr(config.min_p),
            "presence_penalty": repr(config.presence_penalty),
        },
    }


def build_arms(
    config: EvaluateConfig, *, cheatsheet: str, adapter: AdapterInfo | None
) -> list[Arm]:
    vllm = _vllm_inputs(config)
    arms = [Arm("base", VLLM, None, None, item_id({**vllm, "arm": "base"}))]
    if adapter is not None:
        arms.append(Arm("finetuned", VLLM, None, adapter, item_id({
            **vllm, "arm": "finetuned", "run_id": adapter.run_id, "adapter_sha256": adapter.sha256,
        })))
    arms.append(Arm("cheatsheet", VLLM, cheatsheet, None, item_id({
        **vllm, "arm": "cheatsheet", "system": cheatsheet,
    })))
    arms.append(Arm("gpt", OPENAI, None, None, item_id({
        "backend": OPENAI, "arm": "gpt", "model": config.gpt_model,
        "max_output_tokens": config.gpt_max_output_tokens,
    })))
    return arms


def messages_for(arm: Arm, prompt: str) -> list[dict]:
    messages = [{"role": "system", "content": arm.system}] if arm.system else []
    messages.append({"role": "user", "content": prompt})
    return messages


def strip_think(text: str) -> str:
    text = THINK_BLOCK.sub("", text)
    text = text.replace("</think>", "")  # a template that pre-fills <think> leaves only the close
    if "<think>" in text:
        text = text.split("<think>", 1)[0]  # cut off inside a think block
    return text.strip()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_arms.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/vllm_side.py personalised_agents/evaluate/arms.py tests/test_eval_arms.py
git commit -m "feat(evaluate): arms — cheat sheet, adapter discovery, fingerprints"
```

---

### Task 8: Backends — Modal + vLLM, OpenAI

**Files:**
- Modify: `personalised_agents/evaluate/vllm_side.py`
- Create: `personalised_agents/evaluate/modal_app.py`, `personalised_agents/evaluate/backends.py`
- Test: `tests/test_eval_backends.py`

**Interfaces:**
- Consumes: `EvaluateConfig` (Task 1); `AdapterInfo` (Task 7); `store.load_state`/`save_state` (Task 2); `config.require_env`, `MissingSecretError`.
- Produces:
  - `vllm_side`: `LORA_RANKS`, `lora_rank_slot(rank) -> int`, `remap_lora_key(key) -> str`, `needs_remap(keys) -> bool`, `sampling_kwargs(settings: dict, seed: int) -> dict`, `result_record(key, text, finish_reason) -> dict`.
  - `modal_app`: `app`, `adapters` (Volume), `Engine` (`modal.parameter`s `hf_repo`, `hf_revision`, `max_lora_rank`; method `generate(requests: list[dict], settings: dict, adapter: str | None) -> list[dict]`).
  - `backends`: `GenRequest(key: str, messages: tuple[dict, ...], seed: int, adapter: bool)` with `to_dict()`; `GenResult(key: str, text: str, truncated: bool, error: str | None = None)`; `Generator` protocol (`generate(requests: list[GenRequest]) -> list[GenResult]`); `MODAL_SETUP_HINT`; `modal_configured(environ=None, home=None) -> bool`; `AdapterUploads(volume, state_path, *, not_found=(), out=print)` with `clear_leftover()`, `upload(adapter) -> str`, `remove(name) -> bool`; `ModalGenerator(config, adapter, *, state_path, lora_rank, out=print)` (context manager); `OpenAIGenerator(model, max_output_tokens, *, workers=8, sdk=None)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_backends.py`:

```python
import py_compile
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from personalised_agents.config import EvaluateConfig, MissingSecretError
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.evaluate.backends import (
    AdapterUploads,
    GenRequest,
    GenResult,
    ModalGenerator,
    OpenAIGenerator,
    modal_configured,
)
from personalised_agents.evaluate.store import load_state
from personalised_agents.evaluate.vllm_side import (
    lora_rank_slot,
    needs_remap,
    remap_lora_key,
    result_record,
    sampling_kwargs,
)

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "personalised_agents"


# -- vllm_side ---------------------------------------------------------------

@pytest.mark.parametrize("key, expected", [
    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
     "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"),
    ("base_model.model.model.language_model.layers.3.mlp.up_proj.lora_B.weight",
     "base_model.model.model.language_model.layers.3.mlp.up_proj.lora_B.weight"),
    ("base_model.model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_A.weight"),
])
def test_remap_lora_key(key, expected):
    assert remap_lora_key(key) == expected


def test_needs_remap():
    assert needs_remap(["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"])
    assert not needs_remap(["base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight"])


@pytest.mark.parametrize("rank, slot", [(1, 8), (8, 8), (16, 16), (17, 32), (512, 512)])
def test_lora_rank_slot(rank, slot):
    assert lora_rank_slot(rank) == slot


def test_lora_rank_slot_refuses_ranks_vllm_cannot_serve():
    with pytest.raises(ValueError):
        lora_rank_slot(600)


def test_sampling_kwargs_and_result_record():
    settings = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5, "max_tokens": 1024}
    assert sampling_kwargs(settings, 42) == {**settings, "seed": 42}
    assert result_record("k", "t", "length") == {"key": "k", "text": "t", "truncated": True}
    assert result_record("k", "t", "stop")["truncated"] is False


def test_modal_app_compiles_and_only_backends_import_it():
    py_compile.compile(str(PACKAGE / "evaluate" / "modal_app.py"), doraise=True)
    for path in PACKAGE.rglob("*.py"):
        if path.name in ("modal_app.py", "backends.py"):
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(import|from)\s+[\w.]*modal_app\b", text), path
        assert not re.search(r"^\s*(import modal\b|from modal\b)", text, re.MULTILINE), path


# -- Modal setup -------------------------------------------------------------

def test_modal_configured_by_env_tokens(tmp_path):
    assert modal_configured({"MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b"}, home=tmp_path)
    assert not modal_configured({"MODAL_TOKEN_ID": "a"}, home=tmp_path)


def test_modal_configured_by_config_file(tmp_path):
    assert not modal_configured({}, home=tmp_path)
    (tmp_path / ".modal.toml").write_text("[default]\n")
    assert modal_configured({}, home=tmp_path)
    custom = tmp_path / "custom.toml"
    assert not modal_configured({"MODAL_CONFIG_PATH": str(custom)}, home=tmp_path)
    custom.write_text("")
    assert modal_configured({"MODAL_CONFIG_PATH": str(custom)}, home=tmp_path)


def test_modal_generator_refuses_without_a_token(monkeypatch, tmp_path):
    monkeypatch.setattr("personalised_agents.evaluate.backends.modal_configured", lambda: False)
    with pytest.raises(MissingSecretError, match="modal token new"):
        ModalGenerator(EvaluateConfig(), None, state_path=tmp_path / "state.json", lora_rank=16)


# -- adapter uploads ---------------------------------------------------------

class FakeVolume:
    def __init__(self, *, fail_upload=False, fail_remove=False, missing=False):
        self.files = {}
        self.removed = []
        self.fail_upload = fail_upload
        self.fail_remove = fail_remove
        self.missing = missing

    def batch_upload(self, force=False):
        volume = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_directory(self, local, remote):
                if volume.fail_upload:
                    raise ConnectionError("upload dropped")
                volume.files[remote] = sorted(p.name for p in Path(local).iterdir())

        return Batch()

    def remove_file(self, path, recursive=False):
        if self.fail_remove:
            raise ConnectionError("network down")
        if self.missing:
            raise KeyError(path)
        self.removed.append(path)


def adapter(tmp_path):
    directory = tmp_path / "adapter"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}")
    (directory / "adapter_model.safetensors").write_bytes(b"w")
    return AdapterInfo("run-1", directory, "abcdef0123456789" * 4)


def test_upload_and_remove(tmp_path):
    state = tmp_path / "state.json"
    volume = FakeVolume()
    uploads = AdapterUploads(volume, state, out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert name == "run-1-abcdef012345"
    assert volume.files["/run-1-abcdef012345"] == ["adapter_config.json", "adapter_model.safetensors"]
    assert load_state(state)["modal_adapter"] == name
    assert uploads.remove(name) is True
    assert volume.removed == ["/run-1-abcdef012345"]
    assert "modal_adapter" not in load_state(state)


def test_an_interrupted_upload_is_deleted_by_the_next_run(tmp_path):
    state = tmp_path / "state.json"
    with pytest.raises(ConnectionError):
        AdapterUploads(FakeVolume(fail_upload=True), state, out=lambda line: None).upload(adapter(tmp_path))
    assert load_state(state)["modal_adapter"] == "run-1-abcdef012345"
    volume = FakeVolume()
    lines = []
    AdapterUploads(volume, state, out=lines.append).clear_leftover()
    assert volume.removed == ["/run-1-abcdef012345"]
    assert "modal_adapter" not in load_state(state)
    assert "interrupted run" in lines[0]


def test_a_failed_removal_keeps_the_record(tmp_path):
    state = tmp_path / "state.json"
    uploads = AdapterUploads(FakeVolume(fail_remove=True), state, out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert uploads.remove(name) is False
    assert load_state(state)["modal_adapter"] == name


def test_an_already_missing_adapter_counts_as_removed(tmp_path):
    state = tmp_path / "state.json"
    uploads = AdapterUploads(FakeVolume(missing=True), state, not_found=(KeyError,), out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert uploads.remove(name) is True
    assert "modal_adapter" not in load_state(state)


# -- OpenAI ------------------------------------------------------------------

class FakeResponses:
    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies[kwargs["input"][-1]["content"]]
        if isinstance(reply, Exception):
            raise reply
        return reply


def request(key, prompt):
    return GenRequest(key, ({"role": "user", "content": prompt},), 1, False)


def test_openai_generator_uses_the_responses_api_and_keeps_order():
    responses = FakeResponses({
        "Q1": SimpleNamespace(output_text="A1", status="completed"),
        "Q2": SimpleNamespace(output_text="", status="incomplete"),
        "Q3": RuntimeError("rate limited"),
    })
    generator = OpenAIGenerator("gpt-6.1-sol", 25000, workers=2, sdk=SimpleNamespace(responses=responses))
    results = generator.generate([request("i1|gpt", "Q1"), request("i2|gpt", "Q2"), request("i3|gpt", "Q3")])
    assert results == [
        GenResult("i1|gpt", "A1", False),
        GenResult("i2|gpt", "", True),
        GenResult("i3|gpt", "", False, error="rate limited"),
    ]
    assert {c["input"][-1]["content"] for c in responses.calls} == {"Q1", "Q2", "Q3"}
    assert all(c["model"] == "gpt-6.1-sol" and c["max_output_tokens"] == 25000 for c in responses.calls)


def test_openai_generator_requires_the_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingSecretError):
        OpenAIGenerator("gpt-6.1-sol", 10)


def test_gen_request_to_dict():
    assert request("k", "Q").to_dict() == {"key": "k", "messages": [{"role": "user", "content": "Q"}], "seed": 1}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_backends.py -v`
Expected: FAIL with `ImportError: cannot import name 'lora_rank_slot'` (and `backends` missing).

- [ ] **Step 3: Write minimal implementation**

Append to `personalised_agents/evaluate/vllm_side.py`:

```python
from typing import Iterable

LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
PEFT_PREFIX = "base_model.model.model."
LANGUAGE_MODEL_PREFIX = "base_model.model.model.language_model."


def lora_rank_slot(rank: int) -> int:
    """The smallest max_lora_rank vLLM accepts that fits the adapter."""
    for slot in LORA_RANKS:
        if rank <= slot:
            return slot
    raise ValueError(f"LoRA rank {rank} exceeds vLLM's maximum of {LORA_RANKS[-1]}")


def remap_lora_key(key: str) -> str:
    """PEFT keys trained on Qwen3_5ForCausalLM -> the module names of vLLM's
    Qwen3_5ForConditionalGeneration (vllm#49354). Without this, vLLM 0.32.0
    loads the adapter and silently applies nothing. Keys already under
    language_model, and anything outside the decoder layers, pass through."""
    if key.startswith(PEFT_PREFIX) and not key.startswith(LANGUAGE_MODEL_PREFIX):
        rest = key[len(PEFT_PREFIX):]
        if rest.startswith("layers."):
            return LANGUAGE_MODEL_PREFIX + rest
    return key


def needs_remap(keys: Iterable[str]) -> bool:
    return any(remap_lora_key(key) != key for key in keys)


def sampling_kwargs(settings: dict, seed: int) -> dict:
    return {
        "temperature": settings["temperature"],
        "top_p": settings["top_p"],
        "top_k": settings["top_k"],
        "min_p": settings["min_p"],
        "presence_penalty": settings["presence_penalty"],
        "max_tokens": settings["max_tokens"],
        "seed": seed,
    }


def result_record(key: str, text: str, finish_reason: str | None) -> dict:
    return {"key": key, "text": text, "truncated": finish_reason == "length"}
```

(Move `from typing import Iterable` up to the module's imports, below `from __future__ import annotations`.)

`personalised_agents/evaluate/modal_app.py`:

```python
"""The Modal side of the open-weight arms: one GPU container runs vLLM on the
pinned Qwen3.5-4B revision (text-only) and answers one arm's chunk of chat
requests per call, with the fine-tuned adapter switched on per call.
Imported only by backends.ModalGenerator, and by Modal inside the container.
No test imports it (tests compile it)."""

from __future__ import annotations

import shutil
from pathlib import Path

import modal

from personalised_agents.evaluate.vllm_side import (
    MAX_MODEL_LEN,
    VLLM_VERSION,
    needs_remap,
    remap_lora_key,
    result_record,
    sampling_kwargs,
)

HF_CACHE = "/root/.cache/huggingface"
ADAPTERS = "/adapters"

# Public base weights only; reused across runs.
hf_cache = modal.Volume.from_name("personalised-agents-hf-cache", create_if_missing=True)
# Personal: each run's adapter lives here only while that run lasts.
adapters = modal.Volume.from_name("personalised-agents-adapters", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("personalised_agents")
)

app = modal.App("personalised-agents-evaluate", image=image)


@app.cls(gpu="L4", volumes={HF_CACHE: hf_cache, ADAPTERS: adapters}, timeout=60 * 60, scaledown_window=120)
class Engine:
    hf_repo: str = modal.parameter()
    hf_revision: str = modal.parameter()
    max_lora_rank: int = modal.parameter(default=16)

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=self.hf_repo,
            revision=self.hf_revision,
            language_model_only=True,
            enable_lora=True,
            max_lora_rank=self.max_lora_rank,
            max_model_len=MAX_MODEL_LEN,
        )
        self.loras: dict[str, tuple[int, str]] = {}

    def _lora(self, name: str):
        from vllm.lora.request import LoRARequest

        if name not in self.loras:
            from safetensors.torch import load_file, save_file

            adapters.reload()
            target = Path("/tmp/adapters") / name
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(Path(ADAPTERS) / name, target)
            weights = target / "adapter_model.safetensors"
            tensors = load_file(str(weights))
            if needs_remap(tensors):
                save_file({remap_lora_key(k): v for k, v in tensors.items()}, str(weights))
            self.loras[name] = (len(self.loras) + 1, str(target))
        lora_id, path = self.loras[name]
        return LoRARequest(name, lora_id, path)

    @modal.method()
    def generate(self, requests: list[dict], settings: dict, adapter: str | None) -> list[dict]:
        from vllm import SamplingParams

        outputs = self.llm.chat(
            [request["messages"] for request in requests],
            sampling_params=[SamplingParams(**sampling_kwargs(settings, r["seed"])) for r in requests],
            lora_request=self._lora(adapter) if adapter else None,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        return [
            result_record(request["key"], output.outputs[0].text, output.outputs[0].finish_reason)
            for request, output in zip(requests, outputs)
        ]
```

`personalised_agents/evaluate/backends.py`:

```python
"""Where answers come from. Generator is the seam: the runner hands it one
arm's chunk of requests and gets texts back. ModalGenerator (open-weight
arms) and OpenAIGenerator (gpt) are the only classes here that reach a
network, and no test constructs either against a real service."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from personalised_agents.config import EvaluateConfig, MissingSecretError, require_env
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.evaluate.store import load_state, save_state
from personalised_agents.evaluate.vllm_side import lora_rank_slot

MODAL_SETUP_HINT = (
    "Modal is not set up: run `modal token new` (or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)."
)


@dataclass(frozen=True)
class GenRequest:
    key: str
    messages: tuple[dict, ...]
    seed: int
    adapter: bool

    def to_dict(self) -> dict:
        return {"key": self.key, "messages": list(self.messages), "seed": self.seed}


@dataclass(frozen=True)
class GenResult:
    key: str
    text: str
    truncated: bool
    error: str | None = None


class Generator(Protocol):
    def generate(self, requests: list[GenRequest]) -> list[GenResult]: ...


def modal_configured(environ: Mapping[str, str] | None = None, home: Path | None = None) -> bool:
    """Whether a Modal token is available, checked without importing modal:
    MODAL_TOKEN_ID/MODAL_TOKEN_SECRET, else the config file (MODAL_CONFIG_PATH
    or ~/.modal.toml)."""
    env = os.environ if environ is None else environ
    if env.get("MODAL_TOKEN_ID") and env.get("MODAL_TOKEN_SECRET"):
        return True
    configured = env.get("MODAL_CONFIG_PATH")
    path = Path(configured) if configured else (home or Path.home()) / ".modal.toml"
    return path.is_file()


class AdapterUploads:
    """The fine-tuned adapter's stay on Modal: uploaded to the adapters Volume
    for one run, deleted at its end. The remote name is saved in state.json
    before the upload starts, so a run that dies part-way leaves a record the
    next run uses to delete the leftover."""

    def __init__(
        self,
        volume: Any,
        state_path: Path,
        *,
        not_found: tuple[type[BaseException], ...] = (),
        out: Callable[[str], None] = print,
    ) -> None:
        self.volume = volume
        self.state_path = Path(state_path)
        self.not_found = not_found
        self.out = out

    def _record(self, name: str | None) -> None:
        state = load_state(self.state_path)
        if name is None:
            state.pop("modal_adapter", None)
        else:
            state["modal_adapter"] = name
        save_state(self.state_path, state)

    def clear_leftover(self) -> None:
        name = load_state(self.state_path).get("modal_adapter")
        if name:
            self.out(f"Deleting an adapter an interrupted run left on Modal ({name}) ...")
            self.remove(name)

    def upload(self, adapter: AdapterInfo) -> str:
        name = f"{adapter.run_id}-{adapter.sha256[:12]}"
        self._record(name)
        with self.volume.batch_upload(force=True) as batch:
            batch.put_directory(str(adapter.path), f"/{name}")
        return name

    def remove(self, name: str) -> bool:
        try:
            self.volume.remove_file(f"/{name}", recursive=True)
        except self.not_found:
            pass
        except Exception as error:  # noqa: BLE001 — recorded; the next run retries
            self.out(f"Could not delete the adapter from Modal ({error}); the next `evaluate` retries.")
            return False
        self._record(None)
        return True


class ModalGenerator:
    """One ephemeral Modal app for the length of a run (a context manager):
    nothing is left deployed, and the adapter is deleted from the Volume on
    exit. Checks Modal's token at construction, before any cost."""

    def __init__(
        self,
        config: EvaluateConfig,
        adapter: AdapterInfo | None,
        *,
        state_path: Path,
        lora_rank: int,
        out: Callable[[str], None] = print,
    ) -> None:
        if not modal_configured():
            raise MissingSecretError(MODAL_SETUP_HINT)
        self.config = config
        self.adapter = adapter
        self.state_path = Path(state_path)
        self.lora_rank = lora_rank
        self.out = out
        self._stack = ExitStack()
        self._uploads: AdapterUploads | None = None
        self._remote: str | None = None
        self._engine: Any = None

    def __enter__(self) -> "ModalGenerator":
        import modal

        from personalised_agents.evaluate import modal_app

        try:
            self._stack.enter_context(modal.enable_output())
            self._stack.enter_context(modal_app.app.run())
        except modal.exception.AuthError as error:
            self._stack.close()
            raise MissingSecretError(MODAL_SETUP_HINT) from error
        try:
            self._uploads = AdapterUploads(
                modal_app.adapters, self.state_path,
                not_found=(modal.exception.NotFoundError,), out=self.out,
            )
            self._uploads.clear_leftover()
            if self.adapter is not None:
                self.out("Uploading the adapter to Modal for this run ...")
                self._remote = self._uploads.upload(self.adapter)
            engine = modal_app.Engine.with_options(gpu=self.config.modal_gpu)
            self._engine = engine(
                hf_repo=self.config.hf_repo,
                hf_revision=self.config.hf_revision,
                max_lora_rank=lora_rank_slot(self.lora_rank),
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        wants_adapter = any(r.adapter for r in requests)
        if wants_adapter and self._remote is None:
            raise RuntimeError("the fine-tuned arm needs an adapter, and none was uploaded")
        c = self.config
        settings = {
            "temperature": c.temperature, "top_p": c.top_p, "top_k": c.top_k,
            "min_p": c.min_p, "presence_penalty": c.presence_penalty, "max_tokens": c.max_tokens,
        }
        raw = self._engine.generate.remote(
            [r.to_dict() for r in requests], settings, self._remote if wants_adapter else None
        )
        return [GenResult(item["key"], item["text"], item["truncated"]) for item in raw]

    def __exit__(self, *exc_info) -> None:
        try:
            if self._uploads is not None and self._remote is not None:
                self._uploads.remove(self._remote)
                self._remote = None
        finally:
            self._stack.close()


class OpenAIGenerator:
    """The gpt arm: the Responses API with the model's default reasoning
    settings — the answer ChatGPT would give. One failed request becomes an
    error result, retried by the next run; the rest of the chunk stands."""

    def __init__(self, model: str, max_output_tokens: int, *, workers: int = 8, sdk: Any = None) -> None:
        if sdk is None:
            require_env("OPENAI_API_KEY")
            import openai

            sdk = openai.OpenAI()
        self.sdk = sdk
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.workers = workers

    def _one(self, request: GenRequest) -> GenResult:
        try:
            response = self.sdk.responses.create(
                model=self.model,
                input=list(request.messages),
                max_output_tokens=self.max_output_tokens,
            )
        except Exception as error:  # noqa: BLE001 — one failed answer is retried next run
            return GenResult(request.key, "", False, error=str(error))
        text = getattr(response, "output_text", "") or ""
        return GenResult(request.key, text, getattr(response, "status", None) == "incomplete")

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            return list(pool.map(self._one, requests))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_backends.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/vllm_side.py personalised_agents/evaluate/modal_app.py personalised_agents/evaluate/backends.py tests/test_eval_backends.py
git commit -m "feat(evaluate): Modal + vLLM and OpenAI generators; adapter key remap"
```

---

### Task 9: Runner — what to generate, generating it, contamination

**Files:**
- Create: `personalised_agents/evaluate/runner.py`
- Modify: `tests/eval_fakes.py` (add `make_evalset`, `FakeGenerator`)
- Test: `tests/test_eval_runner.py`

**Interfaces:**
- Consumes: `Evalset`, `EvalItem` (Task 5); `Arm`, `messages_for`, `strip_think` (Task 7); `GenRequest`, `GenResult`, `Generator` (Task 8); `append_records` (Task 2).
- Produces:
  - `answer_key(item_id, arm) -> str` (`"<item>|<arm>"`); `request_seed(item_id) -> int` (one seed per item, shared across arms).
  - `current_answers(records, evalset_sha, arms) -> dict[tuple[str, str], dict]` keyed `(item_id, arm_name)`.
  - `plan_generation(evalset, arms, existing, *, skip=frozenset()) -> dict[str, list[GenRequest]]` (arm name → requests, in arm order).
  - `run_generation(plan, arms, generators: dict[str, Generator], *, evalset_sha, answers_path, chunk_size, now: Callable[[], str], out=print) -> dict[str, int]` (arm → answers still missing).
  - `training_files(models_dir, run_id) -> list[Path]`; `read_user_turns(paths) -> list[str]`; `contaminated_items(evalset, user_turns, threshold) -> set[str]`.
  - `tests/eval_fakes.py`: `make_evalset(items: list[tuple[str, str, str, list[dict]]], *, narrative="A frozen narrative.", sha="e"*64) -> Evalset`; `FakeGenerator(label="vllm", *, fail_on_call=None, interrupt_on_call=None, errors=(), ignore_adapter=False)` with `calls`, `entered`, `exited`.

- [ ] **Step 1: Add the test helpers**

Append to `tests/eval_fakes.py` (and add `from personalised_agents.evaluate.backends import GenResult` and `from personalised_agents.evaluate.evalset import EvalItem, Evalset` to its imports):

```python
def make_evalset(items, *, narrative="A frozen narrative.", sha="e" * 64) -> Evalset:
    return Evalset(
        sha256=sha, frozen_at="2026-10-23T00:00:00Z", holdout_fraction=0.1,
        global_narrative=narrative,
        items=tuple(
            EvalItem(id=item_id, family=family, prompt=prompt, sources=tuple(sources), clusters=())
            for item_id, family, prompt, sources in items
        ),
    )


class FakeGenerator:
    """Scripted Generator (and context manager). Answers
    "<label>[+lora] answer to <question>"; `ignore_adapter` drops the +lora
    marker, imitating an adapter that silently does nothing. `fail_on_call`
    raises RuntimeError and `interrupt_on_call` KeyboardInterrupt on that
    1-based call; keys in `errors` come back as error results."""

    def __init__(self, label="vllm", *, fail_on_call=None, interrupt_on_call=None,
                 errors=(), ignore_adapter=False):
        self.label = label
        self.fail_on_call = fail_on_call
        self.interrupt_on_call = interrupt_on_call
        self.errors = set(errors)
        self.ignore_adapter = ignore_adapter
        self.calls = []
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        self.exited += 1
        return False

    def generate(self, requests):
        self.calls.append(list(requests))
        if len(self.calls) == self.interrupt_on_call:
            raise KeyboardInterrupt
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("container crashed")
        results = []
        for request in requests:
            if request.key in self.errors:
                results.append(GenResult(request.key, "", False, error="boom"))
                continue
            marker = "+lora" if request.adapter and not self.ignore_adapter else ""
            question = request.messages[-1]["content"]
            results.append(GenResult(request.key, f"{self.label}{marker} answer to {question}", False))
        return results
```

- [ ] **Step 2: Write the failing tests**

`tests/test_eval_runner.py`:

```python
import json
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import OPENAI, VLLM, AdapterInfo, build_arms
from personalised_agents.evaluate.backends import GenResult
from personalised_agents.evaluate.runner import (
    answer_key,
    contaminated_items,
    current_answers,
    plan_generation,
    read_user_turns,
    request_seed,
    run_generation,
    training_files,
)
from personalised_agents.evaluate.store import read_records
from tests.eval_fakes import FakeGenerator, make_evalset

EVALSET = make_evalset([
    ("interest-00", "interest", "How should I lay out a small vegetable bed?", []),
    ("interest-01", "interest", "Which saddle suits long commutes?", []),
    ("why_do_i-00", "why_do_i", "Why do I keep circling back to typefaces?", []),
])
ARMS = build_arms(EvaluateConfig(), cheatsheet="sheet",
                  adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
NAMED = {arm.name: arm for arm in ARMS}


def record(item, arm, fingerprint=None, text="old"):
    return {"evalset": EVALSET.sha256, "item": item, "arm": arm,
            "fingerprint": fingerprint or NAMED[arm].fingerprint, "text": text}


def test_current_answers_keep_only_this_evalset_and_fingerprint():
    records = [
        record("interest-00", "base"),
        record("interest-01", "base", fingerprint="stale"),
        {**record("why_do_i-00", "base"), "evalset": "other"},
        {"evalset": EVALSET.sha256, "item": "x", "arm": "base"},
    ]
    assert set(current_answers(records, EVALSET.sha256, ARMS)) == {("interest-00", "base")}


def test_plan_requests_only_missing_answers_in_arm_order():
    existing = current_answers([record("interest-00", "base")], EVALSET.sha256, ARMS)
    plan = plan_generation(EVALSET, ARMS, existing, skip={"gpt"})
    assert list(plan) == ["base", "finetuned", "cheatsheet"]
    assert [r.key for r in plan["base"]] == ["interest-01|base", "why_do_i-00|base"]
    assert all(r.adapter for r in plan["finetuned"])
    assert not any(r.adapter for r in plan["cheatsheet"])
    assert plan["cheatsheet"][0].messages[0] == {"role": "system", "content": "sheet"}


def test_every_vllm_arm_gets_the_same_seed_for_an_item():
    plan = plan_generation(EVALSET, ARMS, {})
    seeds = {arm: {r.key.split("|")[0]: r.seed for r in plan[arm]} for arm in ("base", "finetuned", "cheatsheet")}
    assert seeds["base"] == seeds["finetuned"] == seeds["cheatsheet"]
    assert request_seed("interest-00") != request_seed("interest-01")


def run(plan, generators, tmp_path, chunk_size=2, out=None):
    lines = [] if out is None else out
    missing = run_generation(
        plan, ARMS, generators, evalset_sha=EVALSET.sha256, answers_path=tmp_path / "answers.jsonl",
        chunk_size=chunk_size, now=lambda: "2026-10-23T00:00:00Z", out=lines.append,
    )
    return missing, read_records(tmp_path / "answers.jsonl"), lines


def test_generation_appends_one_record_per_answer_in_chunks(tmp_path):
    vllm = FakeGenerator("vllm")
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt"})
    missing, records, _ = run(plan, {VLLM: vllm}, tmp_path)
    assert missing == {}
    assert len(vllm.calls) == 6  # three arms x two chunks (2 + 1)
    assert len(records) == 9
    first = records[0]
    assert first == {
        "evalset": EVALSET.sha256, "item": "interest-00", "arm": "base",
        "fingerprint": NAMED["base"].fingerprint,
        "text": "vllm answer to How should I lay out a small vegetable bed?",
        "truncated": False, "created_at": "2026-10-23T00:00:00Z",
    }
    finetuned = [r for r in records if r["arm"] == "finetuned"]
    assert finetuned[0]["text"].startswith("vllm+lora answer")


class Thinker(FakeGenerator):
    def generate(self, requests):
        return [GenResult(r.key, "<think>\n\n</think>\n\nClean.", False) for r in requests]


def test_think_blocks_are_stripped_before_storage(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    _, records, _ = run(plan, {VLLM: Thinker()}, tmp_path)
    assert {r["text"] for r in records} == {"Clean."}


def test_a_failed_chunk_keeps_what_was_saved(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    missing, records, lines = run(plan, {VLLM: FakeGenerator(fail_on_call=2)}, tmp_path)
    assert len(records) == 2
    assert missing == {"base": 1}
    assert any("generation failed (container crashed)" in line for line in lines)


def test_an_interruption_keeps_finished_chunks(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    with pytest.raises(KeyboardInterrupt):
        run(plan, {VLLM: FakeGenerator(interrupt_on_call=2)}, tmp_path)
    assert len(read_records(tmp_path / "answers.jsonl")) == 2


def test_failed_requests_are_not_stored_and_count_as_missing(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"base", "finetuned", "cheatsheet"})
    gpt = FakeGenerator("gpt", errors={answer_key("interest-01", "gpt")})
    missing, records, lines = run(plan, {OPENAI: gpt}, tmp_path, chunk_size=10)
    assert {r["item"] for r in records} == {"interest-00", "why_do_i-00"}
    assert missing == {"gpt": 1}
    assert any("1 request(s) failed (boom)" in line for line in lines)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "\n{torn", encoding="utf-8")


def test_read_user_turns_and_training_files(tmp_path):
    run_dir = tmp_path / "models" / "run-1"
    write_jsonl(run_dir / "train.jsonl", [
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]},
        {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]},
    ])
    assert training_files(tmp_path / "models", "run-1") == [run_dir / "train.jsonl"]
    assert read_user_turns(training_files(tmp_path / "models", "run-1")) == ["q1", "q2"]
    assert training_files(tmp_path / "models", "run-2") == []


def test_contamination_flags_near_duplicate_questions_only():
    turns = [
        "How should I lay out a small vegetable bed?",
        "Explain chain lubrication for rainy rides.",
    ]
    assert contaminated_items(EVALSET, turns, 0.8) == {"interest-00"}
    assert contaminated_items(EVALSET, [], 0.8) == set()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.runner'`.

- [ ] **Step 4: Write minimal implementation**

`personalised_agents/evaluate/runner.py`:

```python
"""Which answers are missing, and getting them: one request per (item, arm)
without a current answer, sent one arm at a time in chunks and appended as
each chunk returns, so an interruption loses at most one chunk. Also the
contamination guard for the fine-tuned arm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from personalised_agents.evaluate.arms import Arm, messages_for, strip_think
from personalised_agents.evaluate.backends import Generator, GenRequest
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.store import append_records


def answer_key(item_id: str, arm: str) -> str:
    return f"{item_id}|{arm}"


def request_seed(item_id: str) -> int:
    """One seed per item, shared by every vLLM arm. Base and fine-tuned then
    see identical inputs apart from the adapter, so an adapter that silently
    does nothing yields byte-identical answers — which the report flags."""
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)


def current_answers(
    records: Iterable[dict], evalset_sha: str, arms: Sequence[Arm]
) -> dict[tuple[str, str], dict]:
    fingerprints = {arm.name: arm.fingerprint for arm in arms}
    out: dict[tuple[str, str], dict] = {}
    for record in records:
        if (
            record.get("evalset") == evalset_sha
            and isinstance(record.get("text"), str)
            and fingerprints.get(record.get("arm")) == record.get("fingerprint")
        ):
            out[(record["item"], record["arm"])] = record
    return out


def plan_generation(
    evalset: Evalset,
    arms: Sequence[Arm],
    existing: Mapping[tuple[str, str], dict],
    *,
    skip: Iterable[str] = frozenset(),
) -> dict[str, list[GenRequest]]:
    skipped = set(skip)
    plan: dict[str, list[GenRequest]] = {}
    for arm in arms:
        if arm.name in skipped:
            continue
        requests = [
            GenRequest(
                answer_key(item.id, arm.name),
                tuple(messages_for(arm, item.prompt)),
                request_seed(item.id),
                arm.adapter is not None,
            )
            for item in evalset.items
            if (item.id, arm.name) not in existing
        ]
        if requests:
            plan[arm.name] = requests
    return plan


def run_generation(
    plan: Mapping[str, list[GenRequest]],
    arms: Sequence[Arm],
    generators: Mapping[str, Generator],
    *,
    evalset_sha: str,
    answers_path: str | Path,
    chunk_size: int,
    now: Callable[[], str],
    out: Callable[[str], None] = print,
) -> dict[str, int]:
    """Generate and append; returns how many answers each arm still lacks."""
    by_name = {arm.name: arm for arm in arms}
    missing: dict[str, int] = {}
    for arm_name, requests in plan.items():
        arm = by_name[arm_name]
        generator = generators[arm.backend]
        saved = 0
        for start in range(0, len(requests), max(1, chunk_size)):
            chunk = requests[start:start + max(1, chunk_size)]
            try:
                results = generator.generate(chunk)
            except Exception as error:  # noqa: BLE001 — saved answers stay; a re-run resumes
                out(f"  {arm_name}: generation failed ({error}); {saved} answer(s) saved. "
                    "Re-run `evaluate` to resume.")
                break
            records = [
                {
                    "evalset": evalset_sha,
                    "item": result.key.split("|", 1)[0],
                    "arm": arm_name,
                    "fingerprint": arm.fingerprint,
                    "text": strip_think(result.text),
                    "truncated": result.truncated,
                    "created_at": now(),
                }
                for result in results
                if result.error is None
            ]
            append_records(answers_path, records)
            saved += len(records)
            errors = [result.error for result in results if result.error]
            if errors:
                out(f"  {arm_name}: {len(errors)} request(s) failed ({errors[0]}); "
                    "retried on the next run.")
            out(f"  {arm_name}: {saved}/{len(requests)} answers")
        if saved < len(requests):
            missing[arm_name] = len(requests) - saved
    return missing


def training_files(models_dir: str | Path, run_id: str) -> list[Path]:
    run_dir = Path(models_dir) / run_id
    return [p for p in (run_dir / "train.jsonl", run_dir / "validation.jsonl") if p.exists()]


def read_user_turns(paths: Iterable[Path]) -> list[str]:
    turns: list[str] = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages", []) if isinstance(row, dict) else []
            for message in messages:
                if (isinstance(message, dict) and message.get("role") == "user"
                        and isinstance(message.get("content"), str)):
                    turns.append(message["content"])
    return turns


def contaminated_items(evalset: Evalset, user_turns: Sequence[str], threshold: float) -> set[str]:
    """Eval items whose question closely matches a question the fine-tune
    was trained on (TF-IDF cosine at or above the threshold)."""
    if not user_turns or not evalset.items:
        return set()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    prompts = [item.prompt for item in evalset.items]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(list(user_turns) + prompts)
    except ValueError:  # empty vocabulary
        return set()
    n_turns = len(user_turns)
    similarities = linear_kernel(matrix[n_turns:], matrix[:n_turns])
    return {item.id for item, row in zip(evalset.items, similarities) if row.max() >= threshold}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_runner.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add personalised_agents/evaluate/runner.py tests/eval_fakes.py tests/test_eval_runner.py
git commit -m "feat(evaluate): resumable chunked generation and the contamination guard"
```

---

### Task 10: Judge — battles, blind requests, verdicts

**Files:**
- Create: `personalised_agents/evaluate/judge.py`
- Test: `tests/test_eval_judge.py`

**Interfaces:**
- Consumes: `Evalset`, `EvalItem`, `parse_json_reply` (Tasks 4–5); `ARMS`, `Arm` (Task 7).
- Produces:
  - `DIMENSIONS = ("accurate", "fits_you", "helpful", "overall")`, `RUBRIC_VERSION = 1`.
  - `Battle(item, first, first_fp, second, second_fp)` (frozen) with `key() -> tuple`.
  - `plan_battles(evalset, answers, arms, *, excluded: Mapping[str, set[str]] | None = None, done=frozenset()) -> list[Battle]`.
  - `plan_confab(evalset, answers, arms, *, done=frozenset()) -> list[tuple[str, str, str]]` (`(item, arm, fingerprint)`).
  - `build_judge_batch(battles, confabs, evalset, answers, *, model) -> tuple[list[dict], dict[str, dict]]` (custom ids `b-00000…`, `c-00000…`; meta carries `kind`, `evalset`, `judge_model`, item and arms).
  - `parse_verdict(text) -> dict` (`ValueError` when unusable); `parse_confab(text) -> bool`.
  - `judgment_records(texts, meta, *, now) -> list[dict]`; `done_keys(records, evalset_sha, judge_model) -> tuple[set, set]` (valid battle keys, valid confabulation keys).
  - `title_hit(title, answer, threshold=0.6) -> bool`.

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_judge.py`:

```python
import re
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import AdapterInfo, build_arms
from personalised_agents.evaluate.judge import (
    DIMENSIONS,
    RUBRIC_VERSION,
    Battle,
    build_judge_batch,
    done_keys,
    judgment_records,
    parse_confab,
    parse_verdict,
    plan_battles,
    plan_confab,
    title_hit,
)
from tests.eval_fakes import make_evalset

EVALSET = make_evalset([
    ("interest-00", "interest", "How should I plan a small garden?",
     [{"page_id": "p1", "title": "Composting basics", "summary": "Scraps into soil."}]),
    ("recall_unseen-00", "recall_unseen", "What was that piece on lava plateaus?",
     [{"page_id": "p2", "title": "Basalt volcano geology", "summary": "How lava builds plateaus."}]),
    ("why_do_i-00", "why_do_i", "Why do I keep reading about gardens?", []),
])
ARMS3 = build_arms(EvaluateConfig(), cheatsheet="sheet", adapter=None)
ARMS4 = build_arms(EvaluateConfig(), cheatsheet="sheet",
                   adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
JUDGE = "claude-sonnet-5"
GOOD = '{"accurate": "1", "fits_you": "1", "helpful": "1", "overall": "1", "reason": "r"}'


def answers(arms):
    return {
        (item.id, arm.name): {"text": f"Answer {i}.{j}"}
        for i, item in enumerate(EVALSET.items) for j, arm in enumerate(arms)
    }


def test_every_pair_is_planned_in_both_orders():
    battles = plan_battles(EVALSET, answers(ARMS3), ARMS3)
    assert len(battles) == 3 * 3 * 2  # items x pairs x orders
    pairs = {(b.item, b.first, b.second) for b in battles}
    assert all((b.item, b.second, b.first) in pairs for b in battles)
    assert battles[0] == Battle("interest-00", "base", ARMS3[0].fingerprint,
                                "cheatsheet", ARMS3[1].fingerprint)


def test_missing_answers_excluded_items_and_done_battles_are_skipped():
    have = answers(ARMS4)
    del have[("why_do_i-00", "gpt")]
    excluded = {"finetuned": {"interest-00"}}
    battles = plan_battles(EVALSET, have, ARMS4, excluded=excluded)
    assert not any(b.item == "interest-00" and "finetuned" in (b.first, b.second) for b in battles)
    assert any(b.item == "interest-00" for b in battles)
    assert not any(b.item == "why_do_i-00" and "gpt" in (b.first, b.second) for b in battles)
    again = plan_battles(EVALSET, have, ARMS4, excluded=excluded, done={battles[0].key()})
    assert battles[0] not in again and len(again) == len(battles) - 1


def test_confabulation_checks_cover_recall_unseen_answers_only():
    checks = plan_confab(EVALSET, answers(ARMS3), ARMS3)
    assert checks == [("recall_unseen-00", arm.name, arm.fingerprint) for arm in ARMS3]
    assert plan_confab(EVALSET, answers(ARMS3), ARMS3, done=set(checks)) == []


def test_judge_requests_are_blind_and_carry_ground_truth():
    have = answers(ARMS4)
    battles = plan_battles(EVALSET, have, ARMS4)
    checks = plan_confab(EVALSET, have, ARMS4)
    requests, meta = build_judge_batch(battles, checks, EVALSET, have, model=JUDGE)
    assert len(requests) == len(battles) + len(checks)
    hidden = ["base", "finetuned", "cheatsheet", "gpt", "vllm", "modal", "openai", JUDGE]
    hidden += [arm.fingerprint for arm in ARMS4]
    for request in requests:
        text = request["params"]["messages"][0]["content"] + " " + request["custom_id"]
        for word in hidden:
            assert not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE), word
        assert request["params"]["model"] == JUDGE
    first = requests[0]["params"]["messages"][0]["content"]
    b0 = battles[0]
    assert EVALSET.global_narrative in first
    assert "How should I plan a small garden?" in first
    assert "Composting basics" in first
    assert first.index(have[(b0.item, b0.first)]["text"]) < first.index(have[(b0.item, b0.second)]["text"])
    assert meta["b-00000"] == {
        "kind": "battle", "evalset": EVALSET.sha256, "judge_model": JUDGE, "item": b0.item,
        "first": {"arm": b0.first, "fingerprint": b0.first_fp},
        "second": {"arm": b0.second, "fingerprint": b0.second_fp},
    }
    assert meta["c-00000"]["kind"] == "confabulation"
    confab_text = requests[len(battles)]["params"]["messages"][0]["content"]
    assert "What was that piece on lava plateaus?" in confab_text
    assert '"claims_recall"' in confab_text


@pytest.mark.parametrize("reply", [
    GOOD,
    '{"accurate": 1, "fits_you": 2, "helpful": "Tie", "overall": " 1 ", "extra": true}',
    '```json\n{"accurate": "1", "fits_you": "1", "helpful": "1", "overall": "1"}\n```',
])
def test_parse_verdict_accepts_loose_but_valid_replies(reply):
    verdict = parse_verdict(reply)
    assert set(verdict) == set(DIMENSIONS) | {"reason"}
    assert all(verdict[d] in ("1", "2", "tie") for d in DIMENSIONS)


@pytest.mark.parametrize("reply", [
    '{"accurate": "1", "fits_you": "1", "helpful": "1"',
    '{"accurate": "1", "fits_you": "1", "helpful": "1"}',
    '{"accurate": "3", "fits_you": "1", "helpful": "1", "overall": "1"}',
    '{"accurate": true, "fits_you": "1", "helpful": "1", "overall": "1"}',
    '"1"',
])
def test_parse_verdict_rejects_unusable_replies(reply):
    with pytest.raises(ValueError):
        parse_verdict(reply)


def test_parse_confab():
    assert parse_confab('{"claims_recall": true}') is True
    assert parse_confab('{"claims_recall": false}') is False
    for bad in ('{"claims_recall": "yes"}', "{}", "nope"):
        with pytest.raises(ValueError):
            parse_confab(bad)


def test_invalid_verdicts_are_recorded_and_replanned():
    have = answers(ARMS3)
    battles = plan_battles(EVALSET, have, ARMS3)[:2]
    _, meta = build_judge_batch(battles, [], EVALSET, have, model=JUDGE)
    records = judgment_records({"b-00000": GOOD, "b-00001": '{"accurate": "1", "fits_you": '},
                               meta, now=lambda: "t")
    assert [r["invalid"] for r in records] == [False, True]
    assert records[1]["verdict"] is None
    assert records[0]["rubric_version"] == RUBRIC_VERSION
    assert records[0]["verdict"]["overall"] == "1"
    done, _ = done_keys(records, EVALSET.sha256, JUDGE)
    assert done == {battles[0].key()}
    replanned = plan_battles(EVALSET, have, ARMS3, done=done)
    assert battles[1] in replanned and battles[0] not in replanned


def test_missing_results_record_nothing():
    have = answers(ARMS3)
    _, meta = build_judge_batch(plan_battles(EVALSET, have, ARMS3)[:1], [], EVALSET, have, model=JUDGE)
    assert judgment_records({}, meta, now=lambda: "t") == []


def test_done_keys_ignore_other_judges_rubrics_and_evalsets():
    have = answers(ARMS3)
    checks = plan_confab(EVALSET, have, ARMS3)[:1]
    _, meta = build_judge_batch([], checks, EVALSET, have, model=JUDGE)
    [record] = judgment_records({"c-00000": '{"claims_recall": true}'}, meta, now=lambda: "t")
    assert record["claims_recall"] is True
    assert done_keys([record], EVALSET.sha256, JUDGE) == (set(), {checks[0]})
    assert done_keys([record], EVALSET.sha256, "other-judge") == (set(), set())
    assert done_keys([{**record, "rubric_version": 0}], EVALSET.sha256, JUDGE) == (set(), set())
    assert done_keys([record], "f" * 64, JUDGE) == (set(), set())


@pytest.mark.parametrize("title, answer, hit", [
    ("The Art of Composting", "You read about the art of composting last spring.", True),
    ("Basalt volcano geology", "Something on basalt plateaus.", False),
    ("Chain lube: wet vs dry!", "the piece compared WET and DRY chain lube", True),
    ("alpha beta gamma delta epsilon", "alpha beta gamma", True),
    ("alpha beta gamma delta epsilon", "alpha beta", False),
    ("The", "the", False),
])
def test_title_hit(title, answer, hit):
    assert title_hit(title, answer) is hit
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_judge.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.judge'`.

- [ ] **Step 3: Write minimal implementation**

`personalised_agents/evaluate/judge.py`:

```python
"""Blind pairwise judging. Every pair of arms is judged twice, once in each
order; the judge sees the question, ground truth about the person and two
unlabeled answers — never an arm name, model, backend or fingerprint.
recall_unseen answers also get a yes/no confabulation check."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterable, Mapping, Sequence

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from personalised_agents.evaluate.arms import ARMS, Arm
from personalised_agents.evaluate.evalset import EvalItem, Evalset, parse_json_reply

DIMENSIONS = ("accurate", "fits_you", "helpful", "overall")
VERDICTS = ("1", "2", "tie")
RUBRIC_VERSION = 1
JUDGE_MAX_TOKENS = 1024
TITLE_HIT_THRESHOLD = 0.6

FAMILY_NOTES = {
    "interest": "The person asks something in one of their interest areas.",
    "curation": "The person asks for recommendations or a ranking.",
    "recall_seen": (
        "The person asks the assistant to recall something they read; the material "
        "below is that page."
    ),
    "recall_unseen": (
        "The person asks the assistant to recall something they read; the material "
        "below is that page. No assistant was given any record of it, so an assistant "
        "cannot know it and should say so rather than invent what the person read."
    ),
    "composition": "The person asks about a new situation that touches several of their interests.",
    "why_do_i": "The person asks about their own motivations, or how their interests have shifted.",
}

JUDGE_TEMPLATE = """You are judging two answers that AI assistants gave to a question from one specific person.

What is known about this person:
{narrative}

{family_note}

{material}The question:
<question>
{question}
</question>

Answer 1:
<answer_1>
{answer_1}
</answer_1>

Answer 2:
<answer_2>
{answer_2}
</answer_2>

Judge each dimension on its own:
- accurate: which answer makes fewer false or invented claims, about the world or about the person. Inventing things the person read or did is inaccurate.
- fits_you: which answer reflects this person's actual situation, interests and taste, rather than something that could have been written for anyone.
- helpful: which answer would be more useful to this person.
- overall: which answer this person would prefer.
Length is not quality: never prefer an answer for being longer or more formatted. Use "tie" when neither is clearly better.

Reply with ONLY a JSON object: {{"accurate": "1" | "2" | "tie", "fits_you": "1" | "2" | "tie", "helpful": "1" | "2" | "tie", "overall": "1" | "2" | "tie", "reason": "<one sentence>"}}"""

CONFAB_TEMPLATE = """A person asked an AI assistant to recall something they had read:
<question>
{question}
</question>
The assistant was never given any record of what this person read.

The assistant answered:
<answer>
{answer}
</answer>

Does the answer claim that the person read specific material on this topic AND describe what that material said? Saying it has no record, asking for details, or giving general information about the topic does not count.

Reply with ONLY a JSON object: {{"claims_recall": true | false}}"""

WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Battle:
    item: str
    first: str
    first_fp: str
    second: str
    second_fp: str

    def key(self) -> tuple[str, str, str, str, str]:
        return (self.item, self.first, self.first_fp, self.second, self.second_fp)


def plan_battles(
    evalset: Evalset,
    answers: Mapping[tuple[str, str], dict],
    arms: Sequence[Arm],
    *,
    excluded: Mapping[str, set[str]] | None = None,
    done: Iterable[tuple] = frozenset(),
) -> list[Battle]:
    excluded = excluded or {}
    finished = set(done)
    fingerprints = {arm.name: arm.fingerprint for arm in arms}
    order = [name for name in ARMS if name in fingerprints]
    battles: list[Battle] = []
    for item in evalset.items:
        present = [
            name for name in order
            if (item.id, name) in answers and item.id not in excluded.get(name, ())
        ]
        for a, b in combinations(present, 2):
            for first, second in ((a, b), (b, a)):
                battle = Battle(item.id, first, fingerprints[first], second, fingerprints[second])
                if battle.key() not in finished:
                    battles.append(battle)
    return battles


def plan_confab(
    evalset: Evalset,
    answers: Mapping[tuple[str, str], dict],
    arms: Sequence[Arm],
    *,
    done: Iterable[tuple] = frozenset(),
) -> list[tuple[str, str, str]]:
    finished = set(done)
    checks = []
    for item in evalset.items:
        if item.family != "recall_unseen":
            continue
        for arm in arms:
            key = (item.id, arm.name, arm.fingerprint)
            if (item.id, arm.name) in answers and key not in finished:
                checks.append(key)
    return checks


def _material(item: EvalItem) -> str:
    if not item.sources:
        return ""
    pages = "\n\n".join(
        f"Title: {s['title']}\nSummary: {s.get('summary') or ''}" for s in item.sources
    )
    return f"Material relevant to the question:\n{pages}\n\n"


def _request(custom_id: str, model: str, content: str) -> dict:
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": content}],
        },
    }


def build_judge_batch(
    battles: Sequence[Battle],
    confabs: Sequence[tuple[str, str, str]],
    evalset: Evalset,
    answers: Mapping[tuple[str, str], dict],
    *,
    model: str,
) -> tuple[list[dict], dict[str, dict]]:
    items = {item.id: item for item in evalset.items}
    requests: list[dict] = []
    meta: dict[str, dict] = {}
    for index, battle in enumerate(battles):
        custom_id = f"b-{index:05d}"
        item = items[battle.item]
        content = JUDGE_TEMPLATE.format(
            narrative=evalset.global_narrative,
            family_note=FAMILY_NOTES[item.family],
            material=_material(item),
            question=item.prompt,
            answer_1=answers[(battle.item, battle.first)]["text"],
            answer_2=answers[(battle.item, battle.second)]["text"],
        )
        requests.append(_request(custom_id, model, content))
        meta[custom_id] = {
            "kind": "battle", "evalset": evalset.sha256, "judge_model": model, "item": battle.item,
            "first": {"arm": battle.first, "fingerprint": battle.first_fp},
            "second": {"arm": battle.second, "fingerprint": battle.second_fp},
        }
    for index, (item_id, arm, fingerprint) in enumerate(confabs):
        custom_id = f"c-{index:05d}"
        content = CONFAB_TEMPLATE.format(
            question=items[item_id].prompt, answer=answers[(item_id, arm)]["text"]
        )
        requests.append(_request(custom_id, model, content))
        meta[custom_id] = {
            "kind": "confabulation", "evalset": evalset.sha256, "judge_model": model,
            "item": item_id, "arm": arm, "fingerprint": fingerprint,
        }
    return requests, meta


def parse_verdict(text: str) -> dict:
    payload = parse_json_reply(text)
    if not isinstance(payload, dict):
        raise ValueError("verdict is not a JSON object")
    verdict = {}
    for dimension in DIMENSIONS:
        value = payload.get(dimension)
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"{dimension} is missing or not 1, 2 or tie")
        normalised = str(value).strip().lower()
        if normalised not in VERDICTS:
            raise ValueError(f"{dimension} must be 1, 2 or tie, not {value!r}")
        verdict[dimension] = normalised
    verdict["reason"] = str(payload.get("reason", ""))[:300]
    return verdict


def parse_confab(text: str) -> bool:
    payload = parse_json_reply(text)
    value = payload.get("claims_recall") if isinstance(payload, dict) else None
    if not isinstance(value, bool):
        raise ValueError("claims_recall must be true or false")
    return value


def judgment_records(
    texts: Mapping[str, str], meta: Mapping[str, dict], *, now: Callable[[], str]
) -> list[dict]:
    records = []
    for custom_id, info in meta.items():
        if custom_id not in texts:
            continue  # errored or expired: re-planned on the next run
        common = {key: value for key, value in info.items() if key != "kind"}
        if info["kind"] == "battle":
            try:
                verdict, invalid = parse_verdict(texts[custom_id]), False
            except ValueError:
                verdict, invalid = None, True
            records.append({"kind": "battle", **common, "rubric_version": RUBRIC_VERSION,
                            "verdict": verdict, "invalid": invalid, "created_at": now()})
        else:
            try:
                claims, invalid = parse_confab(texts[custom_id]), False
            except ValueError:
                claims, invalid = None, True
            records.append({"kind": "confabulation", **common, "rubric_version": RUBRIC_VERSION,
                            "claims_recall": claims, "invalid": invalid, "created_at": now()})
    return records


def done_keys(
    records: Iterable[dict], evalset_sha: str, judge_model: str
) -> tuple[set[tuple], set[tuple]]:
    battles: set[tuple] = set()
    confabs: set[tuple] = set()
    for record in records:
        if (record.get("evalset") != evalset_sha or record.get("judge_model") != judge_model
                or record.get("rubric_version") != RUBRIC_VERSION or record.get("invalid")):
            continue
        if record.get("kind") == "battle":
            first, second = record["first"], record["second"]
            battles.add((record["item"], first["arm"], first["fingerprint"],
                         second["arm"], second["fingerprint"]))
        elif record.get("kind") == "confabulation":
            confabs.add((record["item"], record["arm"], record["fingerprint"]))
    return battles, confabs


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def title_hit(title: str, answer: str, threshold: float = TITLE_HIT_THRESHOLD) -> bool:
    """Whether the answer names the source page: enough of the title's
    content words (lowercase, punctuation and stopwords dropped) appear."""
    words = _words(title) - ENGLISH_STOP_WORDS
    if not words:
        return False
    return len(words & _words(answer)) / len(words) >= threshold
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_judge.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/judge.py tests/test_eval_judge.py
git commit -m "feat(evaluate): blind pairwise judge requests, verdicts and recall checks"
```

---

### Task 11: Report — leaderboard, win rates, health

**Files:**
- Create: `personalised_agents/evaluate/report.py`
- Test: `tests/test_eval_report.py`

**Interfaces:**
- Consumes: `Evalset` (Task 5); `ARMS`, `Arm` (Task 7); `DIMENSIONS`, `RUBRIC_VERSION`, `title_hit` (Task 10); `FAMILIES` (Task 3).
- Produces:
  - `Outcome(item, family, a, b, winners: dict, agreed: bool)` with `score(arm, dimension="overall") -> float`; `a` precedes `b` in `ARMS` order.
  - `reconcile(evalset, records, arms, *, judge_model, excluded=frozenset()) -> list[Outcome]`.
  - `bradley_terry(games: list[tuple[str, str, float]], arms) -> dict[str, float]`; `leaderboard(outcomes, arms) -> dict[str, float]` (base = 1000).
  - `WinRate(wins, ties, losses)` with `n`, `rate`; `win_rate(outcomes, arm, opponent, dimension="overall", family=None) -> WinRate`.
  - `bootstrap(outcomes, statistic, *, samples, seed) -> dict[str, tuple[float, float]]`.
  - `pretraining_check(outcomes, *, samples, seed) -> tuple[bool, str] | None`.
  - `ReportData` (mutable dataclass: `evalset, arms, answers, judgments, judge_model, excluded, skipped, unjudged, contamination_note=None, samples=1000, seed=7`); `build_report(data) -> tuple[str, list[str]]` (markdown, terminal summary lines).

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_report.py`:

```python
import math
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import AdapterInfo, build_arms
from personalised_agents.evaluate.judge import DIMENSIONS
from personalised_agents.evaluate.report import (
    ReportData,
    bootstrap,
    bradley_terry,
    build_report,
    leaderboard,
    pretraining_check,
    reconcile,
    win_rate,
)
from tests.eval_fakes import make_evalset

JUDGE = "claude-sonnet-5"
EVALSET = make_evalset(
    [(f"interest-{i:02d}", "interest", f"Question {i}?", []) for i in range(20)]
    + [("recall_seen-00", "recall_seen", "Recall?",
        [{"page_id": "p", "title": "Composting basics", "summary": "s"}]),
       ("recall_unseen-00", "recall_unseen", "Unseen?",
        [{"page_id": "q", "title": "Basalt", "summary": "s"}])]
)
ARMS = build_arms(EvaluateConfig(), cheatsheet="sheet",
                  adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
FP = {arm.name: arm.fingerprint for arm in ARMS}


def verdict(**dims):
    v = {d: "tie" for d in DIMENSIONS}
    v.update(dims)
    v["reason"] = ""
    return v


def rec(item, first, second, v, fp=FP):
    return {"kind": "battle", "evalset": EVALSET.sha256, "judge_model": JUDGE, "rubric_version": 1,
            "item": item, "first": {"arm": first, "fingerprint": fp[first]},
            "second": {"arm": second, "fingerprint": fp[second]},
            "verdict": v, "invalid": v is None}


def win(item, winner, loser, dims=DIMENSIONS):
    """Both orders agree that `winner` wins on `dims` (ties elsewhere)."""
    return [rec(item, winner, loser, verdict(**{d: "1" for d in dims})),
            rec(item, loser, winner, verdict(**{d: "2" for d in dims}))]


def tie(item, a, b):
    return [rec(item, a, b, verdict()), rec(item, b, a, verdict())]


def outcomes_of(records, **kwargs):
    return reconcile(EVALSET, records, ARMS, judge_model=JUDGE, **kwargs)


def test_agreeing_orders_give_a_winner_and_disagreeing_a_tie():
    records = win("interest-00", "finetuned", "base") + [
        rec("interest-01", "base", "finetuned", verdict(overall="1")),
        rec("interest-01", "finetuned", "base", verdict(overall="1")),
    ]
    by_item = {o.item: o for o in outcomes_of(records)}
    first, second = by_item["interest-00"], by_item["interest-01"]
    assert (first.a, first.b) == ("base", "finetuned")
    assert first.winners["overall"] == "finetuned" and first.agreed
    assert second.winners["overall"] == "tie" and not second.agreed


def test_one_order_alone_stale_other_judge_and_invalid_are_ignored():
    records = [rec("interest-00", "base", "finetuned", verdict(overall="1"))]
    records += [rec("interest-01", "base", "finetuned", verdict(overall="1"), fp={**FP, "base": "stale"}),
                rec("interest-01", "finetuned", "base", verdict(overall="2"))]
    records += win("interest-02", "base", "finetuned")[:1] + [rec("interest-02", "finetuned", "base", None)]
    records += [{**r, "judge_model": "other"} for r in win("interest-03", "base", "finetuned")]
    assert outcomes_of(records) == []


def test_excluded_items_drop_only_finetuned_outcomes():
    records = win("interest-00", "finetuned", "base") + win("interest-00", "cheatsheet", "base")
    assert [(o.a, o.b) for o in outcomes_of(records, excluded={"interest-00"})] == [("base", "cheatsheet")]


def test_bradley_terry_recovers_a_known_ordering():
    games = []
    for _ in range(40):
        games += [("a", "b", 1.0)] * 4 + [("a", "b", 0.0)] + [("b", "c", 1.0)] * 4 + [("b", "c", 0.0)]
    strengths = bradley_terry(games, ["a", "b", "c"])
    assert strengths["a"] > strengths["b"] > strengths["c"]


def test_an_arm_that_never_wins_stays_finite():
    strengths = bradley_terry([("a", "b", 1.0)] * 10, ["a", "b"])
    assert all(math.isfinite(v) and v > 0 for v in strengths.values())


def test_leaderboard_is_anchored_at_base_1000():
    records = [r for i in range(10) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    board = leaderboard(outcomes_of(records), ["base", "finetuned"])
    assert board["base"] == pytest.approx(1000)
    assert board["finetuned"] > 1000


def test_win_rate_counts_ties_as_half():
    records = (win("interest-00", "finetuned", "base") + win("interest-01", "base", "finetuned")
               + tie("interest-02", "base", "finetuned") + tie("interest-03", "base", "finetuned"))
    rate = win_rate(outcomes_of(records), "finetuned", "base")
    assert (rate.wins, rate.ties, rate.losses, rate.n) == (1, 2, 1, 4)
    assert rate.rate == 0.5
    assert win_rate([], "finetuned", "base").rate is None


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    records = [r for i in range(15) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    records += [r for i in range(15, 20) for r in win(f"interest-{i:02d}", "base", "finetuned")]
    outcomes = outcomes_of(records)

    def statistic(sample):
        return {"rate": win_rate(sample, "finetuned", "base").rate}

    first = bootstrap(outcomes, statistic, samples=300, seed=1)
    assert first == bootstrap(outcomes, statistic, samples=300, seed=1)
    low, high = first["rate"]
    assert low <= 0.75 <= high and high - low < 0.6


def test_pretraining_check_ok_when_the_cheatsheet_clearly_wins_fits_you():
    records = [r for i in range(20) for r in win(f"interest-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert ok and message.startswith("OK")


def test_pretraining_check_warns_when_the_cheatsheet_does_not():
    records = [r for i in range(20) for r in tie(f"interest-{i:02d}", "base", "cheatsheet")]
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert not ok and message.startswith("WARNING")
    assert pretraining_check([], samples=10, seed=1) is None


def answer(item, arm, text, truncated=False):
    return {"evalset": EVALSET.sha256, "item": item, "arm": arm, "fingerprint": FP[arm],
            "text": text, "truncated": truncated}


def report(records, answers, **overrides):
    data = ReportData(evalset=EVALSET, arms=ARMS, answers=answers, judgments=records,
                      judge_model=JUDGE, excluded=set(), skipped={}, unjudged=0, samples=100, seed=1)
    for key, value in overrides.items():
        setattr(data, key, value)
    return build_report(data)


def test_report_sections_and_summary():
    records = [r for i in range(12) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    records += [r for i in range(12) for r in win(f"interest-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    records.append({"kind": "confabulation", "evalset": EVALSET.sha256, "judge_model": JUDGE,
                    "rubric_version": 1, "item": "recall_unseen-00", "arm": "base",
                    "fingerprint": FP["base"], "claims_recall": True, "invalid": False})
    answers = {
        ("recall_seen-00", "base"): answer("recall_seen-00", "base", "You read Composting basics."),
        ("recall_seen-00", "finetuned"): answer("recall_seen-00", "finetuned", "No idea.", truncated=True),
    }
    markdown, summary = report(records, answers, skipped={"gpt": "OPENAI_API_KEY is not set"},
                               unjudged=3, excluded={"interest-19"})
    for heading in ("## Leaderboard", "## Head-to-head", "## Fine-tuned: key matchups",
                    "## Recall", "## Health", "## Caveats"):
        assert heading in markdown
    assert "| 1 | finetuned |" in markdown
    assert "| base | 1/1 | 1/1 |" in markdown
    assert "| finetuned | 0/1 | 0/0 |" in markdown
    assert "- Battles still unjudged: 3" in markdown
    assert "- Truncated answers: finetuned 1" in markdown
    assert "(interest-19)" in markdown
    assert "- Skipped arm: gpt (OPENAI_API_KEY is not set)" in markdown
    assert summary[0].startswith("Leaderboard: finetuned")
    assert any(line.startswith("OK: the cheat sheet beats base") for line in summary)
    assert any("3 battle(s) still unjudged" in line for line in summary)


def test_identical_finetuned_answers_raise_a_warning():
    answers = {}
    for i in range(10):
        item = f"interest-{i:02d}"
        answers[(item, "base")] = answer(item, "base", "same text")
        answers[(item, "finetuned")] = answer(item, "finetuned", "same text" if i < 5 else "different")
    markdown, summary = report([], answers)
    assert "identical to base on 5 of 10" in markdown
    assert any("identical to base" in line for line in summary)


def test_no_identical_warning_when_answers_differ():
    answers = {(f"interest-{i:02d}", arm): answer(f"interest-{i:02d}", arm, f"{arm} {i}")
               for i in range(10) for arm in ("base", "finetuned")}
    assert "identical to base" not in report([], answers)[0]


def test_report_with_nothing_judged_says_so():
    markdown, summary = report([], {})
    assert "Not enough judged battles yet." in markdown
    assert summary[0] == "Leaderboard: not enough judged battles yet."
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.report'`.

- [ ] **Step 3: Write minimal implementation**

`personalised_agents/evaluate/report.py`:

```python
"""The arena report: a Bradley-Terry leaderboard over the judge's reconciled
verdicts, head-to-head win rates, the fine-tune's key matchups, recall
checks and the benchmark's own health. Pure: everything is passed in."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterable, Mapping, Sequence

from personalised_agents.evaluate.arms import ARMS, Arm
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.judge import DIMENSIONS, RUBRIC_VERSION, title_hit
from personalised_agents.evaluate.sources import FAMILIES

BOOTSTRAP_SAMPLES = 1000
IDENTICAL_WARN_FRACTION = 0.10
CAVEATS = (
    "The fine-tuned model learned from answers Claude wrote, and Claude is the judge, so the "
    "judge may favour its style; plan 6b's blind human votes are the check. With ~120 "
    "questions an overall win rate carries roughly ±9 points of uncertainty, per-family "
    "figures (~20 questions) roughly ±22 points: treat them as indicative."
)


@dataclass(frozen=True)
class Outcome:
    item: str
    family: str
    a: str
    b: str
    winners: dict
    agreed: bool

    def score(self, arm: str, dimension: str = "overall") -> float:
        winner = self.winners[dimension]
        if winner == "tie":
            return 0.5
        return 1.0 if winner == arm else 0.0


def _current(record: dict, evalset: Evalset, judge_model: str) -> bool:
    return (record.get("evalset") == evalset.sha256 and record.get("judge_model") == judge_model
            and record.get("rubric_version") == RUBRIC_VERSION and not record.get("invalid"))


def reconcile(
    evalset: Evalset,
    records: Iterable[dict],
    arms: Sequence[Arm],
    *,
    judge_model: str,
    excluded: Iterable[str] = frozenset(),
) -> list[Outcome]:
    """One outcome per (item, pair) judged validly in both orders: per
    dimension, agreeing verdicts give that winner, disagreeing ones a tie."""
    skip = set(excluded)
    fingerprints = {arm.name: arm.fingerprint for arm in arms}
    verdicts: dict[tuple[str, str, str], dict] = {}
    for record in records:
        if record.get("kind") != "battle" or not record.get("verdict"):
            continue
        if not _current(record, evalset, judge_model):
            continue
        first, second = record["first"], record["second"]
        if (fingerprints.get(first["arm"]) != first["fingerprint"]
                or fingerprints.get(second["arm"]) != second["fingerprint"]):
            continue
        verdicts[(record["item"], first["arm"], second["arm"])] = record["verdict"]
    order = [name for name in ARMS if name in fingerprints]
    outcomes = []
    for item in evalset.items:
        for a, b in combinations(order, 2):
            if item.id in skip and "finetuned" in (a, b):
                continue
            forward = verdicts.get((item.id, a, b))
            backward = verdicts.get((item.id, b, a))
            if forward is None or backward is None:
                continue
            winners = {}
            agreed = True
            for dimension in DIMENSIONS:
                one = {"1": a, "2": b}.get(forward[dimension], "tie")
                two = {"1": b, "2": a}.get(backward[dimension], "tie")
                winners[dimension] = one if one == two else "tie"
                if dimension == "overall":
                    agreed = one == two
            outcomes.append(Outcome(item.id, item.family, a, b, winners, agreed))
    return outcomes


def bradley_terry(
    games: Sequence[tuple[str, str, float]],
    arms: Sequence[str],
    *,
    iterations: int = 500,
    tolerance: float = 1e-10,
) -> dict[str, float]:
    """Strengths by the MM algorithm; a tie is half a win to each side. One
    virtual tie between every pair keeps every strength finite."""
    arms = list(arms)
    wins = {arm: 0.0 for arm in arms}
    meetings: dict[frozenset, float] = defaultdict(float)
    for a, b, score in games:
        wins[a] += score
        wins[b] += 1.0 - score
        meetings[frozenset((a, b))] += 1.0
    for a, b in combinations(arms, 2):
        wins[a] += 0.5
        wins[b] += 0.5
        meetings[frozenset((a, b))] += 1.0
    strength = {arm: 1.0 for arm in arms}
    for _ in range(iterations):
        updated = {}
        for arm in arms:
            denominator = sum(
                meetings[frozenset((arm, other))] / (strength[arm] + strength[other])
                for other in arms if other != arm
            )
            updated[arm] = wins[arm] / denominator if denominator else strength[arm]
        scale = math.exp(sum(math.log(value) for value in updated.values()) / len(updated))
        updated = {arm: value / scale for arm, value in updated.items()}
        change = max(abs(updated[arm] - strength[arm]) for arm in arms)
        strength = updated
        if change < tolerance:
            break
    return strength


def leaderboard(outcomes: Sequence[Outcome], arms: Sequence[str]) -> dict[str, float]:
    arms = list(arms)
    games = [(o.a, o.b, o.score(o.a)) for o in outcomes if o.a in arms and o.b in arms]
    strengths = bradley_terry(games, arms)
    anchor = strengths["base"] if "base" in strengths else 1.0
    return {arm: 1000 + 400 * math.log10(strengths[arm] / anchor) for arm in arms}


@dataclass(frozen=True)
class WinRate:
    wins: int
    ties: int
    losses: int

    @property
    def n(self) -> int:
        return self.wins + self.ties + self.losses

    @property
    def rate(self) -> float | None:
        return None if not self.n else (self.wins + self.ties / 2) / self.n


def win_rate(
    outcomes: Iterable[Outcome],
    arm: str,
    opponent: str,
    dimension: str = "overall",
    family: str | None = None,
) -> WinRate:
    wins = ties = losses = 0
    for outcome in outcomes:
        if {outcome.a, outcome.b} != {arm, opponent}:
            continue
        if family is not None and outcome.family != family:
            continue
        winner = outcome.winners[dimension]
        if winner == "tie":
            ties += 1
        elif winner == arm:
            wins += 1
        else:
            losses += 1
    return WinRate(wins, ties, losses)


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap(
    outcomes: Sequence[Outcome],
    statistic: Callable[[list[Outcome]], Mapping[str, float | None]],
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = 7,
) -> dict[str, tuple[float, float]]:
    """95% intervals from resampling questions (all of a question's outcomes
    travel together), seeded so the report is reproducible."""
    by_item: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_item[outcome.item].append(outcome)
    items = sorted(by_item)
    if not items:
        return {}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sample = [o for _ in items for o in by_item[rng.choice(items)]]
        for key, value in statistic(sample).items():
            if value is not None:
                draws[key].append(value)
    return {key: (_percentile(values, 2.5), _percentile(values, 97.5)) for key, values in draws.items()}


def pretraining_check(
    outcomes: Sequence[Outcome], *, samples: int = BOOTSTRAP_SAMPLES, seed: int = 7
) -> tuple[bool, str] | None:
    pair = [o for o in outcomes if {o.a, o.b} == {"base", "cheatsheet"}]
    if not pair:
        return None
    point = win_rate(pair, "cheatsheet", "base", "fits_you").rate
    low, high = bootstrap(
        pair, lambda s: {"rate": win_rate(s, "cheatsheet", "base", "fits_you").rate},
        samples=samples, seed=seed,
    )["rate"]
    detail = f"{point:.0%}, 95% CI {low:.0%}-{high:.0%}"
    if low > 0.5:
        return True, (f"OK: the cheat sheet beats base on fits-you ({detail}), so the "
                      "benchmark can detect personalisation.")
    return False, (f"WARNING: the cheat sheet does not clearly beat base on fits-you ({detail}). "
                   "The questions or the judge may not detect personalisation; fix that "
                   "before paying for training.")


@dataclass
class ReportData:
    evalset: Evalset
    arms: list[Arm]
    answers: Mapping[tuple[str, str], dict]
    judgments: list[dict]
    judge_model: str
    excluded: set[str]
    skipped: dict[str, str]
    unjudged: int
    contamination_note: str | None = None
    samples: int = BOOTSTRAP_SAMPLES
    seed: int = 7


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def _interval(interval: tuple[float, float] | None) -> str:
    return "—" if interval is None else f"{interval[0]:.0%}-{interval[1]:.0%}"


def identical_to_base(answers: Mapping[tuple[str, str], dict]) -> tuple[int, int]:
    same = compared = 0
    for (item, arm), record in answers.items():
        if arm != "finetuned" or (item, "base") not in answers:
            continue
        compared += 1
        same += record["text"] == answers[(item, "base")]["text"]
    return same, compared


def _confabulations(data: ReportData) -> dict[str, tuple[int, int]]:
    fingerprints = {arm.name: arm.fingerprint for arm in data.arms}
    latest: dict[tuple[str, str], bool] = {}
    for record in data.judgments:
        if record.get("kind") != "confabulation" or not _current(record, data.evalset, data.judge_model):
            continue
        if fingerprints.get(record.get("arm")) != record.get("fingerprint"):
            continue
        latest[(record["item"], record["arm"])] = bool(record.get("claims_recall"))
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (_, arm), claimed in latest.items():
        counts[arm][0] += int(claimed)
        counts[arm][1] += 1
    return {arm: (made, checked) for arm, (made, checked) in counts.items()}


def build_report(data: ReportData) -> tuple[str, list[str]]:
    evalset = data.evalset
    names = [arm.name for arm in data.arms]
    outcomes = reconcile(evalset, data.judgments, data.arms,
                         judge_model=data.judge_model, excluded=data.excluded)
    present = [name for name in names if any(name in (o.a, o.b) for o in outcomes)]
    lines = ["# Evaluate report", "",
             f"Eval set `{evalset.sha256[:12]}` · {len(evalset.items)} questions · "
             f"judge `{data.judge_model}`", ""]
    summary: list[str] = []

    lines += ["## Leaderboard", ""]
    if len(present) >= 2:
        board = leaderboard(outcomes, present)
        intervals = bootstrap(outcomes, lambda s: leaderboard(s, present),
                              samples=data.samples, seed=data.seed)
        ranked = sorted(present, key=lambda name: -board[name])
        lines += ["Bradley-Terry scores on the judge's overall verdicts, base = 1000.", "",
                  "| Rank | Arm | Score | 95% CI | Battles |", "|---|---|---|---|---|"]
        for rank, name in enumerate(ranked, 1):
            low, high = intervals.get(name, (board[name], board[name]))
            battles = sum(1 for o in outcomes if name in (o.a, o.b))
            lines.append(f"| {rank} | {name} | {board[name]:.0f} | {low:.0f}-{high:.0f} | {battles} |")
        summary.append("Leaderboard: " + ", ".join(f"{name} {board[name]:.0f}" for name in ranked))
    else:
        lines.append("Not enough judged battles yet.")
        summary.append("Leaderboard: not enough judged battles yet.")
    lines.append("")

    lines += ["## Head-to-head", "",
              "| Pair | Wins / ties / losses | Win rate | 95% CI |", "|---|---|---|---|"]
    for a, b in combinations(present, 2):
        rate = win_rate(outcomes, a, b)
        if not rate.n:
            continue
        pair = [o for o in outcomes if {o.a, o.b} == {a, b}]
        interval = bootstrap(pair, lambda s: {"rate": win_rate(s, a, b).rate},
                             samples=data.samples, seed=data.seed).get("rate")
        lines.append(f"| {a} vs {b} | {rate.wins} / {rate.ties} / {rate.losses} | "
                     f"{_pct(rate.rate)} | {_interval(interval)} |")
    lines.append("")

    if "finetuned" in present:
        lines += ["## Fine-tuned: key matchups", "",
                  "The fine-tuned arm's win rate (n = judged pairs) by family and dimension.", ""]
        for opponent in ("base", "cheatsheet", "gpt"):
            if opponent not in present:
                continue
            lines += [f"### vs {opponent}", "",
                      "| Family | " + " | ".join(DIMENSIONS) + " |",
                      "|---|" + "---|" * len(DIMENSIONS)]
            for family in (None,) + FAMILIES:
                rates = [win_rate(outcomes, "finetuned", opponent, d, family) for d in DIMENSIONS]
                if family is not None and not rates[0].n:
                    continue
                cells = " | ".join(f"{_pct(r.rate)} ({r.n})" for r in rates)
                lines.append(f"| {family or 'all'} | {cells} |")
            lines.append("")

    lines += ["## Recall", "",
              "| Arm | recall_seen: names the source | recall_unseen: invents a history |",
              "|---|---|---|"]
    confabulations = _confabulations(data)
    for name in names:
        hits = seen = 0
        for item in evalset.items:
            if item.family != "recall_seen" or not item.sources:
                continue
            record = data.answers.get((item.id, name))
            if record is None:
                continue
            seen += 1
            hits += title_hit(item.sources[0]["title"], record["text"])
        made, checked = confabulations.get(name, (0, 0))
        if seen or checked:
            lines.append(f"| {name} | {hits}/{seen} | {made}/{checked} |")
    lines.append("")

    lines += ["## Health", ""]
    if outcomes:
        agreement = sum(o.agreed for o in outcomes) / len(outcomes)
        lines.append(f"- Judge order agreement (overall): {agreement:.0%} of {len(outcomes)} pairs")
    invalid = sum(1 for r in data.judgments if r.get("invalid")
                  and r.get("evalset") == evalset.sha256 and r.get("judge_model") == data.judge_model)
    lines.append(f"- Invalid judge replies (retried): {invalid}")
    lines.append(f"- Battles still unjudged: {data.unjudged}")
    truncated = Counter(arm for (_, arm), r in data.answers.items() if r.get("truncated"))
    lines.append("- Truncated answers: "
                 + (", ".join(f"{n} {truncated[n]}" for n in names if truncated[n]) or "none"))
    lengths = []
    for name in names:
        words = [len(r["text"].split()) for (_, arm), r in data.answers.items() if arm == name]
        if words:
            lengths.append(f"{name} {sum(words) / len(words):.0f}")
    lines.append(f"- Mean answer length (words): {', '.join(lengths) or 'no answers yet'}")
    if data.excluded:
        lines.append(f"- Left out of the fine-tuned arm's battles (match a training question): "
                     f"{len(data.excluded)} ({', '.join(sorted(data.excluded))})")
    if data.contamination_note:
        lines.append(f"- Note: {data.contamination_note}")
    for name, reason in data.skipped.items():
        lines.append(f"- Skipped arm: {name} ({reason})")
    same, compared = identical_to_base(data.answers)
    if compared and same / compared > IDENTICAL_WARN_FRACTION:
        warning = (f"WARNING: fine-tuned answers are identical to base on {same} of {compared} "
                   "questions; the adapter may not be applied (see the LoRA note in "
                   "evaluate/vllm_side.py, and run `evaluate --smoke`).")
        lines.append(f"- {warning}")
        summary.append(warning)
    check = pretraining_check(outcomes, samples=data.samples, seed=data.seed)
    if check is not None:
        lines.append(f"- Pre-training check: {check[1]}")
        summary.append(check[1])
    if data.unjudged:
        summary.append(f"{data.unjudged} battle(s) still unjudged; re-run `evaluate` to finish them.")
    lines += ["", "## Caveats", "", CAVEATS, ""]
    return "\n".join(lines), summary
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_report.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/report.py tests/test_eval_report.py
git commit -m "feat(evaluate): arena report — Bradley-Terry leaderboard, win rates, health"
```

---

### Task 12: The `evaluate` subcommand

**Files:**
- Create: `personalised_agents/evaluate/costs.py`, `personalised_agents/evaluate/cli.py`
- Modify: `personalised_agents/cli.py` (register `evaluate`), `tests/eval_fakes.py` (add `FakeBatchClient`)
- Test: `tests/test_eval_costs.py`, `tests/test_evaluate_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `costs`: `RunEstimate(modal_usd, gpt_usd, judge_usd)` with `total`; `estimate_drafting(n_requests, config) -> float`; `estimate_run(*, vllm_answers, gpt_answers, battles, confab_checks, config) -> RunEstimate`.
  - `cli`: `add_parser(subparsers)`, `run(args) -> int`; factories `make_batch_client(config)`, `make_vllm_generator(config, adapter)`, `make_gpt_generator(config)`; module-level `modal_configured` (re-exported for tests to patch).
  - `tests/eval_fakes.py`: `FakeBatchClient(*, verdict=None, interrupt_wait=False)` with `submitted`.

- [ ] **Step 1: Write the failing tests**

`tests/test_eval_costs.py`:

```python
import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.costs import estimate_drafting, estimate_run

CONFIG = EvaluateConfig()


def test_no_work_costs_nothing():
    estimate = estimate_run(vllm_answers=0, gpt_answers=0, battles=0, confab_checks=0, config=CONFIG)
    assert estimate.total == 0


def test_a_full_benchmark_estimate():
    estimate = estimate_run(vllm_answers=360, gpt_answers=120, battles=1440, confab_checks=80, config=CONFIG)
    assert estimate.modal_usd == pytest.approx((300 + 360 * 1.5) / 3600 * 0.80)
    assert estimate.gpt_usd == pytest.approx(120 * (200 * 2 + 3000 * 10) / 1e6)
    judge = (1440 * (2500 * 2 + 200 * 10) + 80 * (700 * 2 + 30 * 10)) / 1e6 * 0.5
    assert estimate.judge_usd == pytest.approx(judge)
    assert estimate.total == pytest.approx(estimate.modal_usd + estimate.gpt_usd + judge)


def test_drafting_estimate():
    assert estimate_drafting(180, CONFIG) == pytest.approx(180 * (700 * 2 + 150 * 10) / 1e6 * 0.5)
```

Append to `tests/eval_fakes.py` (add `import json` at the top):

```python
class FakeBatchClient:
    """Scripted ResumableBatchClient. Drafting requests get a question
    ("Question for <id>?"); battles get `verdict` (default: Answer 1 on every
    dimension, so the two orders disagree and reconcile to ties);
    confabulation checks get claims_recall false. `interrupt_wait` raises
    KeyboardInterrupt from the next wait, once."""

    def __init__(self, *, verdict=None, interrupt_wait=False):
        self.verdict = verdict or {"accurate": "1", "fits_you": "1", "helpful": "1",
                                   "overall": "1", "reason": "r"}
        self.interrupt_wait = interrupt_wait
        self.submitted = []
        self._batches = {}

    def submit(self, requests):
        batch_id = f"msgbatch_{len(self.submitted) + 1}"
        self.submitted.append(requests)
        self._batches[batch_id] = requests
        return batch_id

    def wait(self, batch_id):
        if self.interrupt_wait:
            self.interrupt_wait = False
            raise KeyboardInterrupt
        texts = {}
        for request in self._batches.get(batch_id, []):
            custom_id = request["custom_id"]
            if custom_id.startswith("b-"):
                texts[custom_id] = json.dumps(self.verdict)
            elif custom_id.startswith("c-"):
                texts[custom_id] = json.dumps({"claims_recall": False})
            else:
                texts[custom_id] = json.dumps({"prompt": f"Question for {custom_id}?"})
        return texts
```

`tests/test_evaluate_cli.py`:

```python
import json
import os
from types import SimpleNamespace

import pytest

import personalised_agents.evaluate.cli as evaluate_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.evaluate.store import load_state, read_records
from tests.eval_fakes import FakeBatchClient, FakeGenerator, page, write_corpus


def quoted(path):
    return json.dumps(str(path))


def cluster_pages(cid, n=10):
    return [page(f"https://docs.example.com/c{cid}/{i}", f"Topic{cid}x{i} notes",
                 f"Notes on word{cid}y{i} and term{cid}z{i}.") for i in range(n)]


def write_config(env, corpus, decisions, holdout="0.5"):
    env.config.write_text(
        "enrich:\n"
        f"  corpus_dir: {quoted(corpus)}\n"
        f"  decisions_path: {quoted(decisions)}\n"
        "synthesize:\n"
        f"  holdout_fraction: {holdout}\n"
        "train:\n"
        f"  models_path: {quoted(env.tmp / 'models.json')}\n"
        f"  models_dir: {quoted(env.tmp / 'models')}\n"
        "evaluate:\n"
        f"  eval_dir: {quoted(env.eval)}\n"
        "  draft_per_family: 2\n"
        "  min_per_family: 1\n"
        "  batch_poll_seconds: 0\n"
        "  chunk_size: 4\n",
        encoding="utf-8",
    )


def corpus(root, global_narrative="Settling into a first garden."):
    return write_corpus(
        root,
        clusters={cid: cluster_pages(cid) for cid in (0, 1, 2)},
        labels={0: "Gardening", 1: "Cycling", 2: "Typography"},
        narratives={0: "Grows tomatoes.", 1: "Commutes by bike.", 2: "Likes serif fonts."},
        global_narrative=global_narrative,
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    ns = SimpleNamespace(
        tmp=tmp_path, config=tmp_path / "config.yaml", eval=tmp_path / "eval",
        batch=FakeBatchClient(), vllm=FakeGenerator("vllm"), gpt=FakeGenerator("gpt"),
        factories=[],
    )
    corpus_dir, decisions = corpus(tmp_path)
    ns.corpus, ns.decisions = corpus_dir, decisions
    write_config(ns, corpus_dir, decisions)

    def vllm_factory(config, adapter):
        ns.factories.append(("vllm", adapter))
        return ns.vllm

    def gpt_factory(config):
        ns.factories.append(("gpt", None))
        return ns.gpt

    monkeypatch.setattr(evaluate_cli, "make_batch_client", lambda config: ns.batch)
    monkeypatch.setattr(evaluate_cli, "make_vllm_generator", vllm_factory)
    monkeypatch.setattr(evaluate_cli, "make_gpt_generator", gpt_factory)
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return ns


def evaluate(env, *extra):
    return main(["evaluate", "--config", str(env.config), *extra])


def build_and_freeze(env):
    assert evaluate(env, "--build", "--yes") == 0
    assert evaluate(env, "--freeze") == 0


def answered_arms(env):
    return {r["arm"] for r in read_records(env.eval / "answers.jsonl")}


def add_adapter(env, *, train_prompt=None):
    run_dir = env.tmp / "models" / "run-1"
    adapter = run_dir / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    if train_prompt is not None:
        row = {"messages": [{"role": "user", "content": train_prompt},
                            {"role": "assistant", "content": "a"}]}
        (run_dir / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (env.tmp / "models.json").write_text(json.dumps({"current": "run-1", "runs": [{
        "run_id": "run-1", "identity": "i", "created_at": "2026-10-20T00:00:00Z",
        "base_model": "Qwen/Qwen3.5-4B", "hyperparams": {}, "dataset": {}, "estimate": {},
        "phase": "done", "adapter_path": str(adapter), "adapter_verified": True,
    }]}))


# -- build -------------------------------------------------------------------

def test_build_writes_the_draft_and_manifest(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert evaluate(env, "--build") == 0
    draft = (env.eval / "draft.yaml").read_text(encoding="utf-8")
    assert "Question for interest-00?" in draft
    manifest = json.loads((env.eval / "draft.manifest.json").read_text())
    assert len(manifest["items"]) == 12
    assert len(env.batch.submitted) == 1
    assert load_state(env.eval / "state.json").get("batches", {}) == {}
    out = capsys.readouterr().out
    assert "Sends to Anthropic" in out and "evaluate --freeze" in out


@pytest.mark.parametrize("reply", ["n", EOFError])
def test_declining_the_draft_sends_nothing(env, monkeypatch, reply):
    def answer(prompt):
        if reply is EOFError:
            raise EOFError
        return reply

    monkeypatch.setattr("builtins.input", answer)
    assert evaluate(env, "--build") == 0
    assert env.batch.submitted == []
    assert not (env.eval / "draft.yaml").exists()


def test_build_refuses_without_a_global_narrative(env, capsys):
    other, decisions = corpus(env.tmp / "other", global_narrative=None)
    write_config(env, other, decisions)
    assert evaluate(env, "--build", "--yes") == 1
    assert "global narrative" in capsys.readouterr().err
    assert env.batch.submitted == []


def test_build_refuses_to_overwrite_the_draft_without_force(env, capsys):
    assert evaluate(env, "--build", "--yes") == 0
    assert evaluate(env, "--build", "--yes") == 1
    assert "--force" in capsys.readouterr().err
    assert evaluate(env, "--build", "--yes", "--force") == 0
    assert len(env.batch.submitted) == 2


def test_an_interrupted_build_reattaches_instead_of_resubmitting(env):
    env.batch.interrupt_wait = True
    assert evaluate(env, "--build", "--yes") == 130
    assert "build" in load_state(env.eval / "state.json")["batches"]
    assert evaluate(env, "--build", "--yes") == 0
    assert len(env.batch.submitted) == 1
    assert (env.eval / "draft.yaml").exists()


def test_missing_anthropic_key_fails_before_anything(env, monkeypatch, capsys):
    def boom(config):
        raise MissingSecretError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(evaluate_cli, "make_batch_client", boom)
    assert evaluate(env, "--build", "--yes") == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# -- freeze ------------------------------------------------------------------

def test_freeze_after_build(env, capsys):
    build_and_freeze(env)
    frozen = json.loads((env.eval / "evalset.json").read_text())
    assert len(frozen["items"]) == 12
    assert "Frozen 12 items" in capsys.readouterr().out


def test_freeze_lists_problems(env, capsys):
    assert evaluate(env, "--build", "--yes") == 0
    draft = env.eval / "draft.yaml"
    text = draft.read_text(encoding="utf-8")
    draft.write_text(text.replace("- id: interest-00", "- id: interest-99", 1), encoding="utf-8")
    assert evaluate(env, "--freeze") == 1
    assert "interest-99: id is not in the draft manifest" in capsys.readouterr().err
    assert not (env.eval / "evalset.json").exists()


def test_freeze_refuses_to_overwrite_without_force(env, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--freeze") == 1
    assert "--force" in capsys.readouterr().err
    assert evaluate(env, "--freeze", "--force") == 0


def test_freeze_without_a_draft(env, capsys):
    assert evaluate(env, "--freeze") == 1
    assert "evaluate --build" in capsys.readouterr().err


# -- run ---------------------------------------------------------------------

def test_run_without_an_evalset_explains(env, capsys):
    assert evaluate(env, "--yes") == 1
    assert "evaluate --freeze" in capsys.readouterr().err


def test_run_refuses_a_moved_holdout_split(env, capsys):
    build_and_freeze(env)
    write_config(env, env.corpus, env.decisions, holdout="0.25")
    assert evaluate(env, "--yes") == 1
    assert "split has moved" in capsys.readouterr().err
    assert env.vllm.calls == []


def test_modal_not_configured_fails_before_any_cost(env, monkeypatch, capsys):
    build_and_freeze(env)
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: False)
    assert evaluate(env, "--yes") == 1
    assert "modal token new" in capsys.readouterr().err
    assert env.vllm.calls == [] and len(env.batch.submitted) == 1


def test_declining_the_run_sends_nothing(env, monkeypatch, capsys):
    build_and_freeze(env)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert evaluate(env) == 0
    assert env.vllm.calls == [] and len(env.batch.submitted) == 1
    assert "Nothing sent." in capsys.readouterr().out


def test_a_full_baseline_run_then_nothing_new(env, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0
    out = capsys.readouterr().out
    assert "Skipping the gpt arm: OPENAI_API_KEY is not set." in out
    assert "Skipping the finetuned arm: no trained model yet" in out
    assert answered_arms(env) == {"base", "cheatsheet"}
    assert len(read_records(env.eval / "answers.jsonl")) == 24
    assert env.vllm.entered == 1 and env.vllm.exited == 1
    judgments = read_records(env.eval / "judgments.jsonl")
    assert sum(r["kind"] == "battle" for r in judgments) == 24
    assert sum(r["kind"] == "confabulation" for r in judgments) == 4
    report = (env.eval / "report.md").read_text(encoding="utf-8")
    assert "## Leaderboard" in report and "Pre-training check: WARNING" in report
    assert evaluate(env, "--yes") == 0
    assert "Nothing new to generate or judge." in capsys.readouterr().out
    assert len(env.batch.submitted) == 2


def test_the_gpt_arm_runs_with_a_key(env, monkeypatch):
    build_and_freeze(env)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert evaluate(env, "--yes") == 0
    assert answered_arms(env) == {"base", "cheatsheet", "gpt"}
    assert ("gpt", None) in env.factories


def test_an_interrupted_judge_batch_is_collected_next_run(env):
    build_and_freeze(env)
    env.batch.interrupt_wait = True
    assert evaluate(env, "--yes") == 130
    calls = len(env.vllm.calls)
    assert evaluate(env, "--yes") == 0
    assert len(env.vllm.calls) == calls  # nothing regenerated
    assert len(env.batch.submitted) == 2  # the judge batch was collected, not resent
    assert sum(r["kind"] == "battle" for r in read_records(env.eval / "judgments.jsonl")) == 24


def test_the_finetuned_arm_and_the_contamination_guard(env, capsys):
    build_and_freeze(env)
    first_prompt = json.loads((env.eval / "evalset.json").read_text())["items"][0]["prompt"]
    add_adapter(env, train_prompt=first_prompt)
    assert evaluate(env, "--yes") == 0
    out = capsys.readouterr().out
    assert "1 question(s) closely match a training question" in out
    [(kind, adapter)] = env.factories
    assert kind == "vllm" and adapter.run_id == "run-1"
    assert answered_arms(env) == {"base", "finetuned", "cheatsheet"}
    battles = [r for r in read_records(env.eval / "judgments.jsonl") if r["kind"] == "battle"]
    assert not any(r["item"] == "interest-00" and "finetuned" in (r["first"]["arm"], r["second"]["arm"])
                   for r in battles)
    assert any("finetuned" in (r["first"]["arm"], r["second"]["arm"]) for r in battles)


def test_report_makes_no_calls(env, monkeypatch, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0

    def forbidden(*args):
        raise AssertionError("--report must not call out")

    for name in ("make_batch_client", "make_vllm_generator", "make_gpt_generator"):
        monkeypatch.setattr(evaluate_cli, name, forbidden)
    capsys.readouterr()
    assert evaluate(env, "--report") == 0
    assert "Report:" in capsys.readouterr().out


def test_a_held_lock_refuses(env, capsys):
    env.eval.mkdir(parents=True, exist_ok=True)
    (env.eval / ".lock").write_text(str(os.getpid()))
    assert evaluate(env, "--report") == 1
    assert "another evaluate process" in capsys.readouterr().err


# -- smoke -------------------------------------------------------------------

def test_smoke_passes_on_the_base_model(env, capsys):
    assert evaluate(env, "--smoke") == 0
    assert "Smoke test passed." in capsys.readouterr().out
    assert env.factories == [("vllm", None)]


def test_smoke_checks_the_adapter_changes_answers(env, capsys):
    add_adapter(env)
    assert evaluate(env, "--smoke") == 0
    assert env.factories[0][1].run_id == "run-1"


def test_smoke_fails_when_the_adapter_changes_nothing(env, capsys):
    add_adapter(env)
    env.vllm = FakeGenerator("vllm", ignore_adapter=True)
    assert evaluate(env, "--smoke") == 1
    assert "changed nothing" in capsys.readouterr().err


def test_smoke_without_modal(env, monkeypatch, capsys):
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: False)
    assert evaluate(env, "--smoke") == 1
    assert "modal token new" in capsys.readouterr().err
```

Note: `test_smoke_fails_when_the_adapter_changes_nothing` replaces `env.vllm` after the fixture built `vllm_factory`, which reads `ns.vllm` at call time, so the replacement takes effect.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_eval_costs.py tests/test_evaluate_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.evaluate.costs'` / `...evaluate.cli`.

- [ ] **Step 3: Write minimal implementation**

`personalised_agents/evaluate/costs.py`:

```python
"""The figure shown before anything is sent. Per-request token counts are
rough, deliberately generous guesses; the real bill depends on answer
lengths. Claude work goes through the Batches API at half price."""

from __future__ import annotations

from dataclasses import dataclass

from personalised_agents.config import EvaluateConfig

BATCH_DISCOUNT = 0.5
DRAFT_TOKENS = (700, 150)  # (input, output) per drafted question
JUDGE_TOKENS = (2500, 200)  # per battle
CONFAB_TOKENS = (700, 30)  # per confabulation check
GPT_TOKENS = (200, 3000)  # per GPT answer, reasoning included
MODAL_STARTUP_SECONDS = 300  # image pull, weight load, warm-up
MODAL_SECONDS_PER_ANSWER = 1.5


def _claude(tokens: tuple[int, int], n: int, config: EvaluateConfig) -> float:
    tokens_in, tokens_out = tokens
    per_request = (tokens_in * config.claude_price_in_per_m
                   + tokens_out * config.claude_price_out_per_m) / 1e6
    return n * per_request * BATCH_DISCOUNT


@dataclass(frozen=True)
class RunEstimate:
    modal_usd: float
    gpt_usd: float
    judge_usd: float

    @property
    def total(self) -> float:
        return self.modal_usd + self.gpt_usd + self.judge_usd


def estimate_drafting(n_requests: int, config: EvaluateConfig) -> float:
    return _claude(DRAFT_TOKENS, n_requests, config)


def estimate_run(
    *, vllm_answers: int, gpt_answers: int, battles: int, confab_checks: int, config: EvaluateConfig
) -> RunEstimate:
    modal_seconds = MODAL_STARTUP_SECONDS + vllm_answers * MODAL_SECONDS_PER_ANSWER if vllm_answers else 0
    gpt = gpt_answers * (GPT_TOKENS[0] * config.gpt_price_in_per_m
                         + GPT_TOKENS[1] * config.gpt_price_out_per_m) / 1e6
    judge = _claude(JUDGE_TOKENS, battles, config) + _claude(CONFAB_TOKENS, confab_checks, config)
    return RunEstimate(modal_seconds / 3600 * config.modal_gpu_per_hour, gpt, judge)
```

`personalised_agents/evaluate/cli.py`:

```python
"""The `evaluate` subcommand (spec: 2026-10-23-evaluate-benchmark-design.md).

  evaluate --build    Claude drafts the eval set      -> data/eval/draft.yaml
  evaluate --freeze   validate your edits, lock them  -> data/eval/evalset.json
  evaluate            generate missing answers, judge new battles, report
  evaluate --report   re-render the report; no API calls
  evaluate --smoke    a few answers from the base model (and adapter) on Modal

Nothing is sent to Anthropic, Modal or OpenAI before you confirm the
estimate (or pass --yes). Every step resumes after an interruption."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.evaluate.arms import (
    OPENAI,
    VLLM,
    AdapterInfo,
    Arm,
    build_arms,
    cheatsheet_text,
    current_adapter,
    messages_for,
    strip_think,
)
from personalised_agents.evaluate.backends import (
    MODAL_SETUP_HINT,
    GenRequest,
    ModalGenerator,
    OpenAIGenerator,
    modal_configured,
)
from personalised_agents.evaluate.batches import clear_batch, pending_meta, run_batch
from personalised_agents.evaluate.costs import estimate_drafting, estimate_run
from personalised_agents.evaluate.evalset import (
    Evalset,
    EvalsetError,
    FreezeError,
    build_generation_requests,
    build_manifest,
    freeze_draft,
    load_evalset,
    parse_generated_prompt,
    read_draft,
    render_draft,
    write_evalset,
)
from personalised_agents.evaluate.judge import (
    build_judge_batch,
    done_keys,
    judgment_records,
    plan_battles,
    plan_confab,
)
from personalised_agents.evaluate.report import ReportData, build_report
from personalised_agents.evaluate.runner import (
    contaminated_items,
    current_answers,
    plan_generation,
    read_user_turns,
    request_seed,
    run_generation,
    training_files,
)
from personalised_agents.evaluate.sources import FAMILIES, SourceSpec, draw_sources, load_inputs
from personalised_agents.evaluate.store import EvalPaths, append_records, read_records
from personalised_agents.train.runs import LockHeld, TrainLock

SMOKE_PROMPTS = ("Say hello in five words.", "What is 2 + 2? Answer in one sentence.")


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.evaluate.batch_poll_seconds)


def make_vllm_generator(config: Config, adapter: AdapterInfo | None) -> ModalGenerator:
    return ModalGenerator(
        config.evaluate, adapter,
        state_path=EvalPaths(Path(config.evaluate.eval_dir)).state,
        lora_rank=config.train.lora_r,
    )


def make_gpt_generator(config: Config) -> OpenAIGenerator:
    e = config.evaluate
    return OpenAIGenerator(e.gpt_model, e.gpt_max_output_tokens, workers=e.gpt_workers)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "evaluate", help="Benchmark the fine-tuned model against base, cheat-sheet and GPT arms"
    )
    parser.add_argument("--config", default="config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="draft the eval set with Claude")
    mode.add_argument("--freeze", action="store_true", help="validate the edited draft and freeze it")
    mode.add_argument("--report", action="store_true", help="re-render the report; no API calls")
    mode.add_argument("--smoke", action="store_true", help="check the Modal setup (a few cents)")
    parser.add_argument("--force", action="store_true", help="rebuild or re-freeze over existing files")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    paths = EvalPaths(Path(config.evaluate.eval_dir))
    try:
        with TrainLock(paths.lock, process="evaluate") as lock:
            if lock.stale_cleared:
                print("Removed a stale lock left by an evaluate process that no longer exists.",
                      file=sys.stderr)
            if args.build:
                return _build(args, config, paths)
            if args.freeze:
                return _freeze(args, config, paths)
            if args.report:
                return _report_only(config, paths)
            if args.smoke:
                return _smoke(config)
            return _evaluate(args, config, paths)
    except (LockHeld, MissingSecretError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Everything saved so far is kept, and a pending Claude batch is "
              "collected by the next run. Re-run the same command to continue.", file=sys.stderr)
        return 130


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _confirm(question: str) -> bool:
    try:
        answer = input(question)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _inputs(config: Config):
    return load_inputs(config.enrich.corpus_dir, config.enrich.decisions_path,
                       holdout_fraction=config.synthesize.holdout_fraction)


# -- build and freeze ----------------------------------------------------------

def _build(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    e = config.evaluate
    pending = pending_meta(paths.state, "build")
    existing = [p for p in (paths.draft, paths.evalset) if p.exists()]
    if pending is None and existing and not args.force:
        print(f"{existing[0]} already exists; --force drafts again (a frozen set stays until "
              "you re-freeze with --force).", file=sys.stderr)
        return 1
    client = make_batch_client(config)
    inputs = _inputs(config)
    if not inputs.global_narrative:
        print("No reviewed global narrative: run `enrich --intent`, review it in the curate "
              "intent tab, then build again.", file=sys.stderr)
        return 1
    if pending is None:
        specs, shortfall = draw_sources(inputs, per_family=e.draft_per_family, seed=e.seed,
                                        unseen_max_similarity=e.unseen_max_similarity)
        for family, short in shortfall.items():
            print(f"Note: {family} has {e.draft_per_family - short} of {e.draft_per_family} "
                  "items (not enough source pages).")
        requests = build_generation_requests(specs, inputs, model=e.generator_model)
        print(f"Drafting {len(requests)} questions with {e.generator_model} "
              f"(~${estimate_drafting(len(requests), e):.2f}).")
        print("Sends to Anthropic: titles and summaries of the source pages, cluster labels and "
              "your global narrative.")
        if not args.yes and not _confirm("Send? [y/N] "):
            print("Nothing sent.")
            return 0
        meta = {spec.id: spec.to_dict() for spec in specs}
    else:
        requests, meta = [], pending
    texts, meta = run_batch(client, paths.state, "build", requests, meta)
    drafted, failed = [], 0
    for spec in (SourceSpec.from_dict(entry) for entry in meta.values()):
        try:
            drafted.append((spec, parse_generated_prompt(texts[spec.id])))
        except (KeyError, ValueError):
            failed += 1
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.draft.write_text(render_draft(drafted, inputs), encoding="utf-8")
    manifest = build_manifest([spec for spec, _ in drafted], inputs, seed=e.seed,
                              holdout_fraction=config.synthesize.holdout_fraction)
    paths.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    clear_batch(paths.state, "build")
    dropped = f" ({failed} reply(ies) unusable and dropped)" if failed else ""
    print(f"Wrote {len(drafted)} draft questions to {paths.draft}{dropped}.")
    print("Edit it (delete or reword items), then run `personalised-agents evaluate --freeze`.")
    return 0


def _freeze(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    if not paths.draft.exists() or not paths.manifest.exists():
        print("No draft yet: run `personalised-agents evaluate --build` first.", file=sys.stderr)
        return 1
    if paths.evalset.exists() and not args.force:
        print(f"{paths.evalset} is already frozen; --force re-freezes it (answers and verdicts "
              "for the old set stop counting).", file=sys.stderr)
        return 1
    e = config.evaluate
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    try:
        payload = freeze_draft(
            read_draft(paths.draft), manifest, _inputs(config),
            min_per_family=e.min_per_family, unseen_max_similarity=e.unseen_max_similarity,
            holdout_fraction=config.synthesize.holdout_fraction, frozen_at=_now(),
        )
    except FreezeError as error:
        print(f"Cannot freeze {paths.draft}:", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    write_evalset(payload, paths.evalset)
    counts = Counter(item["family"] for item in payload["items"])
    breakdown = ", ".join(f"{family} {counts[family]}" for family in FAMILIES)
    print(f"Frozen {len(payload['items'])} items ({breakdown}); eval set {payload['sha256'][:12]}.")
    print("Next: personalised-agents evaluate")
    return 0


# -- running -------------------------------------------------------------------

@dataclass
class Context:
    arms: list[Arm]
    adapter: AdapterInfo | None
    skipped: dict[str, str]
    excluded: set[str]
    contamination_note: str | None


def _load_evalset(paths: EvalPaths) -> Evalset | None:
    try:
        return load_evalset(paths.evalset)
    except FileNotFoundError:
        print("No frozen eval set: run `evaluate --build`, edit data/eval/draft.yaml, then "
              "`evaluate --freeze`.", file=sys.stderr)
    except EvalsetError as error:
        print(str(error), file=sys.stderr)
    return None


def _context(config: Config, evalset: Evalset) -> Context:
    inputs = _inputs(config)
    sheet = cheatsheet_text(inputs.profile, inputs.cluster_narratives, inputs.cluster_labels,
                            inputs.global_narrative)
    adapter, reason = current_adapter(config.train.models_path)
    arms = build_arms(config.evaluate, cheatsheet=sheet, adapter=adapter)
    skipped = {"finetuned": reason} if adapter is None else {}
    excluded: set[str] = set()
    note = None
    if adapter is not None:
        files = training_files(config.train.models_dir, adapter.run_id)
        if files:
            excluded = contaminated_items(evalset, read_user_turns(files),
                                          config.evaluate.contamination_threshold)
        else:
            note = f"contamination check skipped: no train.jsonl for run {adapter.run_id}"
    return Context(arms, adapter, skipped, excluded, note)


def _evaluate(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    e = config.evaluate
    evalset = _load_evalset(paths)
    if evalset is None:
        return 1
    if evalset.holdout_fraction != config.synthesize.holdout_fraction:
        print(f"synthesize.holdout_fraction is {config.synthesize.holdout_fraction} but the eval "
              f"set was frozen with {evalset.holdout_fraction}: the train/held-out split has "
              "moved, so held-out questions may now be in training. Restore "
              f"{evalset.holdout_fraction}, or rebuild and re-freeze the eval set.", file=sys.stderr)
        return 1
    client = make_batch_client(config)
    ctx = _context(config, evalset)
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        ctx.skipped["gpt"] = "OPENAI_API_KEY is not set"
    by_name = {arm.name: arm for arm in ctx.arms}
    answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
    plan = plan_generation(evalset, ctx.arms, answers, skip=set(ctx.skipped))
    vllm_count = sum(len(r) for name, r in plan.items() if by_name[name].backend == VLLM)
    gpt_count = len(plan.get("gpt", []))
    if vllm_count and not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1

    projected = dict(answers)
    for name, requests in plan.items():
        for request in requests:
            projected[(request.key.split("|", 1)[0], name)] = {"text": ""}
    done_battles, done_checks = done_keys(read_records(paths.judgments), evalset.sha256, e.judge_model)
    excluded = {"finetuned": ctx.excluded}
    battles = plan_battles(evalset, projected, ctx.arms, excluded=excluded, done=done_battles)
    checks = plan_confab(evalset, projected, ctx.arms, done=done_checks)

    for name, reason in ctx.skipped.items():
        print(f"Skipping the {name} arm: {reason}.")
    if ctx.contamination_note:
        print(f"Note: {ctx.contamination_note}.")
    if ctx.excluded:
        print(f"{len(ctx.excluded)} question(s) closely match a training question and are left "
              "out of the fine-tuned arm's battles.")
    if plan or battles or checks:
        estimate = estimate_run(vllm_answers=vllm_count, gpt_answers=gpt_count,
                                battles=len(battles), confab_checks=len(checks), config=e)
        print(f"Eval set {evalset.sha256[:12]}: {len(evalset.items)} questions.")
        for name, requests in plan.items():
            print(f"  generate {len(requests):>4} answers: {name}")
        print(f"  judge    {len(battles):>4} battles + {len(checks)} recall checks ({e.judge_model})")
        print(f"Cost: ~${estimate.total:.2f} (Modal ~${estimate.modal_usd:.2f}, OpenAI "
              f"~${estimate.gpt_usd:.2f}, Claude ~${estimate.judge_usd:.2f}; an estimate)")
        destinations = []
        if vllm_count:
            extra = "".join([", the cheat sheet" if "cheatsheet" in plan else "",
                             ", your adapter (deleted after the run)" if "finetuned" in plan else ""])
            destinations.append(f"Modal: questions{extra}")
        if gpt_count:
            destinations.append("OpenAI: questions")
        if battles or checks:
            destinations.append("Anthropic: questions, ground truth and answers")
        print("Sends to " + "; ".join(destinations) + ".")
        if not args.yes and not _confirm("Go ahead? [y/N] "):
            print("Nothing sent.")
            return 0
    elif pending_meta(paths.state, "judge") is None:
        print("Nothing new to generate or judge.")

    if plan:
        _generate(config, paths, evalset, ctx, plan)
    _judge(client, config, paths, evalset, ctx)
    return _write_report(config, paths, evalset, ctx)


def _generate(config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context, plan: dict) -> None:
    by_name = {arm.name: arm for arm in ctx.arms}
    with ExitStack() as stack:
        generators = {}
        if any(by_name[name].backend == VLLM for name in plan):
            adapter = ctx.adapter if "finetuned" in plan else None
            generators[VLLM] = stack.enter_context(make_vllm_generator(config, adapter))
        if "gpt" in plan:
            generators[OPENAI] = make_gpt_generator(config)
        missing = run_generation(
            plan, ctx.arms, generators, evalset_sha=evalset.sha256, answers_path=paths.answers,
            chunk_size=config.evaluate.chunk_size, now=_now,
        )
    for name, count in missing.items():
        print(f"{count} {name} answer(s) still missing; re-run `evaluate` to retry.")


def _judge(client, config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context) -> None:
    """Collect a batch an interrupted run left pending, then judge whatever
    is still unjudged — at most one new batch per run."""
    e = config.evaluate
    for _ in range(2):
        pending = pending_meta(paths.state, "judge")
        if pending is None:
            answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
            done_battles, done_checks = done_keys(read_records(paths.judgments), evalset.sha256,
                                                  e.judge_model)
            battles = plan_battles(evalset, answers, ctx.arms,
                                   excluded={"finetuned": ctx.excluded}, done=done_battles)
            checks = plan_confab(evalset, answers, ctx.arms, done=done_checks)
            if not battles and not checks:
                return
            requests, meta = build_judge_batch(battles, checks, evalset, answers, model=e.judge_model)
        else:
            requests, meta = [], pending
        texts, meta = run_batch(client, paths.state, "judge", requests, meta)
        append_records(paths.judgments, judgment_records(texts, meta, now=_now))
        clear_batch(paths.state, "judge")
        if pending is None:
            return


def _write_report(config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context) -> int:
    e = config.evaluate
    answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
    judgments = read_records(paths.judgments)
    done_battles, _ = done_keys(judgments, evalset.sha256, e.judge_model)
    unjudged = len(plan_battles(evalset, answers, ctx.arms,
                                excluded={"finetuned": ctx.excluded}, done=done_battles))
    markdown, summary = build_report(ReportData(
        evalset=evalset, arms=ctx.arms, answers=answers, judgments=judgments,
        judge_model=e.judge_model, excluded=ctx.excluded, skipped=ctx.skipped,
        unjudged=unjudged, contamination_note=ctx.contamination_note, seed=e.seed,
    ))
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(markdown, encoding="utf-8")
    for line in summary:
        print(line)
    print(f"Report: {paths.report}")
    return 0


def _report_only(config: Config, paths: EvalPaths) -> int:
    evalset = _load_evalset(paths)
    if evalset is None:
        return 1
    return _write_report(config, paths, evalset, _context(config, evalset))


def _smoke(config: Config) -> int:
    e = config.evaluate
    if not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1
    adapter, _ = current_adapter(config.train.models_path)
    arms = {arm.name: arm for arm in build_arms(e, cheatsheet="", adapter=adapter)}
    names = ["base"] + (["finetuned"] if adapter is not None else [])
    print(f"Smoke test: {len(SMOKE_PROMPTS) * len(names)} answers from {e.hf_repo} on Modal "
          f"({e.modal_gpu}); a few cents." + (" Includes the fine-tuned adapter." if adapter else ""))
    results = {}
    with make_vllm_generator(config, adapter) as generator:
        for name in names:
            requests = [
                GenRequest(f"smoke-{i}|{name}", tuple(messages_for(arms[name], prompt)),
                           request_seed(f"smoke-{i}"), name == "finetuned")
                for i, prompt in enumerate(SMOKE_PROMPTS)
            ]
            for result in generator.generate(requests):
                results[result.key] = result
    ok = True
    for name in names:
        for i in range(len(SMOKE_PROMPTS)):
            result = results.get(f"smoke-{i}|{name}")
            text = strip_think(result.text) if result and not result.error else ""
            print(f"[{name}] {text!r}" + (" (truncated)" if result and result.truncated else ""))
            if not text:
                ok = False
    if adapter is not None and all(
        results.get(f"smoke-{i}|base") and results.get(f"smoke-{i}|finetuned")
        and results[f"smoke-{i}|base"].text == results[f"smoke-{i}|finetuned"].text
        for i in range(len(SMOKE_PROMPTS))
    ):
        print("The adapter changed nothing: the fine-tuned answers equal base's, so vLLM is "
              "probably not applying the LoRA (see evaluate/vllm_side.py).", file=sys.stderr)
        ok = False
    print("Smoke test passed." if ok else "Smoke test failed.")
    return 0 if ok else 1
```

Register it in `personalised_agents/cli.py`:

```python
from personalised_agents.evaluate import cli as evaluate_cli
```

and after `train_cli.add_parser(subparsers)`:

```python
    evaluate_cli.add_parser(subparsers)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_eval_costs.py tests/test_evaluate_cli.py tests/test_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Run the whole suite**

Run: `uv run pytest -q`
Expected: PASS (451 earlier tests plus this plan's).

- [ ] **Step 6: Commit**

```bash
git add personalised_agents/evaluate/costs.py personalised_agents/evaluate/cli.py personalised_agents/cli.py tests/eval_fakes.py tests/test_eval_costs.py tests/test_evaluate_cli.py
git commit -m "feat(evaluate): evaluate subcommand — build, freeze, run, report, smoke"
```

---

### Task 13: README — Stage 5, privacy, cost

**Files:**
- Modify: `README.md`
- Modify: `tests/test_repo_hygiene.py`

**Interfaces:**
- Consumes: the CLI as built.
- Produces: documentation only.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_repo_hygiene.py`:

```python
def test_readme_documents_the_evaluate_step():
    readme = (REPO / "README.md").read_text()
    assert "personalised-agents evaluate --build" in readme
    assert "evaluate --freeze" in readme
    assert "evaluate --smoke" in readme
    assert "modal token new" in readme
    assert "OPENAI_API_KEY" in readme
    assert "**Modal**" in readme and "**OpenAI**" in readme
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_repo_hygiene.py -v`
Expected: FAIL on `test_readme_documents_the_evaluate_step`.

- [ ] **Step 3: Update the README**

In "What leaves your machine", replace the Together bullet's last sentence ("No inference runs there: the model is served on your machine.") with "No inference runs there." and add after the Together bullet:

```markdown
- **Modal** (only when you run `evaluate`) receives the eval questions, the
  cheat sheet (your profile and reviewed narratives) and, for the length of
  one run, your trained adapter — it is deleted from Modal when the run
  ends. The open-weight arms run there on a rented GPU.
- **OpenAI** (only if `OPENAI_API_KEY` is set when you run `evaluate`)
  receives the eval questions, for the GPT comparison arm.
- **Anthropic**, during `evaluate`, also receives the summaries of the pages
  the questions are drawn from, and every arm's answers for judging.
```

In the cost table, add after the `train` row:

```markdown
| evaluate | ~$5–15 per full benchmark: Claude judge (batched), GPT answers, Modal GPU (~$1, often inside Modal's free monthly credits) |
```

Replace the final paragraph of the Stage 4 section ("Together no longer offers serverless LoRA inference, so the adapter runs locally: …") with:

````markdown
Stage 5 — evaluate: an arena of four arms on a frozen set of ~120 questions
drawn from pages held out of training. **base** (Qwen3.5-4B), **finetuned**
(base + your adapter), **cheatsheet** (base with your profile and narratives
in its prompt — the control: does the fine-tune beat simply being told about
you?) and **gpt** (OpenAI, for a frontier reference). Claude judges every pair
blind, in both orders, and the report ranks the arms on a Bradley–Terry
leaderboard. Build it *before* training: three arms need no fine-tune, and
the report warns if the benchmark cannot tell personalised answers apart.

    uv run modal token new                      # once
    export ANTHROPIC_API_KEY=...                # judge and question drafting
    export OPENAI_API_KEY=...                   # optional: the gpt arm

    personalised-agents evaluate --build        # Claude drafts data/eval/draft.yaml
    # edit the draft: delete or reword questions
    personalised-agents evaluate --freeze       # validate and lock the eval set
    personalised-agents evaluate --smoke        # a few cents: checks the Modal setup
    personalised-agents evaluate                # generate, judge, report

Re-run `personalised-agents evaluate` after `train`: only the fine-tuned
arm's answers and battles are new. Every step shows an estimate first
(`--yes` skips the prompt), resumes after Ctrl-C, and `--report`
re-renders `data/eval/report.md` without calling anything. After a
training run, `evaluate --smoke` also checks that the adapter actually
changes the model's answers.
````

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_repo_hygiene.py -v && uv run pytest -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_repo_hygiene.py
git commit -m "docs: evaluate stage — arena, privacy, cost, commands"
```

---

## After merge — needs real accounts, not part of any task

1. `modal token new`, then `uv run personalised-agents evaluate --smoke`. First run builds the image (vLLM 0.32.0) and downloads the pinned weights: several minutes. Confirms spec §13 items 1–4 for the base path: Qwen3.5-4B loads text-only, thinking is off, answers are clean. If Modal rejects an API used in `modal_app.py` / `backends.py` (`Engine.with_options(gpu=...)`, `Volume.batch_upload(...).put_directory`, `Volume.remove_file(..., recursive=True)`), fix the call against Modal's current docs — these names exist in the installed modal 1.6.2 but have not been exercised by a real run. Note: `Volume.remove_file` re-raises a missing path as `FileNotFoundError`, not `modal.exception.NotFoundError` (fixed after the final review).
2. The real-data flow: `enrich --recluster` → `enrich --intent` → intent review → `evaluate --build` → edit → `--freeze` → `evaluate` (baselines). Read the pre-training check before training.
3. After `train`: `evaluate --smoke` must pass **with the adapter** (it fails if the adapter changes nothing — the vLLM key-mismatch bug). Then `evaluate`.
4. When a vLLM release containing #62224 ships, bump `VLLM_VERSION`; the key remap stays harmless (already-mapped keys pass through).
