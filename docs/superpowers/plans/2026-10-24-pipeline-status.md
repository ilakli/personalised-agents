# Pipeline Status (Plan 7a) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the agent docs (`docs/design.md`, `docs/decomposition.md`, `CLAUDE.md`, `AGENTS.md`), a `personalised-agents status [--json]` command that works out every phase, step and the Next action from `data/`, and a read-only `pipeline` tab in the curate app that shows it.

**Architecture:** A new Python package `pipeline/` — `snapshot.py` (facts read lazily from `data/`, each a presettable `cached_property`), `steps.py` (one state-rule function per step), `actions.py` (the fixed command table), `status.py` (phases, Next, JSON and text), `cli.py`. It reuses each stage's own readers and estimators: `evaluate`'s planning moves into `evaluate/planning.py`, `export` exposes `select_from_files`. The Node server gets `GET /api/pipeline` (runs `status --json` with the venv's Python) and `GET /api/keys` (presence only); the React app gets a `pipeline` tab, first and default.

**Tech Stack:** Python 3.12 via `uv` (pytest); the existing web app: TypeScript, React 18, Hono on Node, vitest + testing-library.

**Spec:** `docs/superpowers/specs/2026-10-24-pipeline-app-design.md` (§1–§4, §6 GET only, §8, §9, §10; §5 and the POST routes are plan 7b).

**Not in this plan:** running stages from the app, the run card, Stop, `POST /api/keys`, `modal-connect` execution (plan 7b). In 7a the tab shows the command to type for every runnable step.

## Global Constraints

- The browser only displays and sends clicks; Python decides pipeline state; the Node server never reads `data/` for pipeline state (it calls `status --json`).
- `status` makes no network call, writes nothing, and never prints a key value; key presence only.
- Privacy contract: never commit anything from `data/` or any `*.jsonl`; tests build data in `tmp_path` / `mkdtempSync` with `docs.example.com`.
- No test makes a network call or runs real stages; the server's command runner is injected in tests.
- UI matches the existing app: monospace, 720px `.shell`, `.card`, black active tab, grey `.meta`; only existing colours.
- Run both suites before every commit that touches their side: `uv run pytest -q`, `cd web && npm test`.
- Commit after each task with a conventional-commit message ending in `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Spec deviations (deliberate, discovered while planning)

1. **Actions on review steps.** Spec §3 says actions are offered only on `ready`/`stale` steps, but its own §2 gives the eval-draft review step the `evaluate-freeze` action. Actions are offered on `review`, `ready` and `stale` steps.
2. **Two more actions** for recovery: `evaluate-rebuild` (`evaluate --build --force`, when `holdout_fraction` moved) and `evaluate-refreeze` (`evaluate --freeze --force`, when `evalset.json` cannot be trusted).
3. **A `hint` field on steps and Next**, for what to do when there is neither a tab nor an action (edit the draft; read `report.md`).
4. **Intent "done" needs no failed narratives.** `enrich --intent` drafts the global card only when every cluster has a record (`intent_run`: `if undecided or failed: awaiting-review`), so leftover validation failures keep the intent step `ready` (re-run to retry).
5. **The global card is stale when the narratives changed**: its `intent_id` is the hash of the current effective narratives, exactly as `intent_run` computes it. A *rejected* card is a `review` (edit it), because re-running reuses a card whose narratives are unchanged.
6. **`App` takes `initialMode`** (default `"pipeline"`), so the existing review-tab tests keep rendering the domains tab directly.
7. **`pipeline/snapshot.py`** is added beside spec §10's modules: the facts every step reads, each a `cached_property` a test can preset, so step rules are tested without building whole `data/` trees.

## Review Focus

1. **A corrupt or hand-edited file** (`models.json` unreadable, `evalset.json` tampered) — `status` must still answer, naming the problem on the step, not crash. → Task 6 `test_evalset_that_cannot_be_trusted_offers_a_refreeze`, Task 7 `test_unreadable_models_json_blocks_train_with_the_reason`.
2. **A fresh clone with no `data/` at all** — `status` (and the tab) must say "Read your browser history", not fail. → Task 8 `test_status_on_an_empty_tree_points_at_extract`.
3. **`status` itself failing** (wrong venv, exception) — the tab shows a readable error, not a blank page. → Task 9 `test_a_failing_status_is_a_500_with_its_message`, Task 10 `test_status_error_is_shown`.
4. **Keys leaking** into `status --json` or `/api/keys`. → Task 8 `test_status_json_never_contains_a_key_value`, Task 9 `test_keys_report_presence_only`.
5. **Staleness at the edges** — files written in the same instant are not stale; an intent re-run after synthesize makes synthesize stale. → Task 7 `test_synthesize_is_stale_only_when_older_than_intent`.

## File Structure

Python (create):
- `docs/design.md`, `docs/decomposition.md`, `CLAUDE.md`, `AGENTS.md` — agent docs.
- `personalised_agents/evaluate/planning.py` — `Context`, `load_context`, `RunPlan`, `plan_run` (moved out of `evaluate/cli.py`).
- `personalised_agents/pipeline/__init__.py` (empty), `actions.py`, `snapshot.py`, `steps.py`, `status.py`, `cli.py`.
- `tests/pipeline_fakes.py` — `make_config`, `snap`, file writers.
- Tests: `tests/test_pipeline_actions.py`, `tests/test_pipeline_steps.py`, `tests/test_pipeline_status.py`.

Python (modify):
- `personalised_agents/evaluate/cli.py` — uses `planning`; `--smoke` writes `smoke.json`.
- `personalised_agents/evaluate/store.py` — `EvalPaths.smoke`.
- `personalised_agents/export/cli.py` — `select_from_files`.
- `personalised_agents/curate/cli.py` — passes `PA_PYTHON`, `PA_REPO_ROOT`.
- `personalised_agents/cli.py` — registers `status`.
- `README.md`, `tests/test_repo_hygiene.py`, `tests/test_evaluate_cli.py`, `tests/test_export.py`, `tests/test_curate_cli.py`.

Web (create): `web/server/pipeline.ts`, `web/server/keys.ts`, `web/src/PipelineMode.tsx`, `web/test/pipeline-api.test.ts`, `web/test/pipeline-mode.test.tsx`.
Web (modify): `web/server/app.ts`, `web/server/index.ts`, `web/src/App.tsx`, `web/src/styles.css`, `web/test/modes.test.tsx`.

---

### Task 1: Agent docs — design, decomposition, CLAUDE.md / AGENTS.md

**Files:**
- Create: `docs/design.md`, `docs/decomposition.md`, `CLAUDE.md`, `AGENTS.md`
- Test: `tests/test_repo_hygiene.py` (append)

**Interfaces:**
- Consumes: nothing.
- Produces: the documents later tasks keep current (they describe `pipeline/` as it will exist after this plan).

- [ ] **Step 1: Write the failing test**

Append to `tests/test_repo_hygiene.py`:

```python
def test_agent_docs_exist_and_point_to_each_other():
    claude = (REPO / "CLAUDE.md").read_text()
    assert claude == (REPO / "AGENTS.md").read_text()
    for needle in ("docs/design.md", "docs/decomposition.md", "uv run pytest -q", "npm test", "data/"):
        assert needle in claude
    design = (REPO / "docs" / "design.md").read_text()
    for phase in ("Curate data", "Prepare evals", "Train", "Compare"):
        assert phase in design
    for rule in ("What leaves your machine", "NO_THINKING", "--yes", "personalised-agents status"):
        assert rule in design
    decomposition = (REPO / "docs" / "decomposition.md").read_text()
    for reuse in ("claude_batch", "NO_THINKING", "evaluate/batches", "evaluate/store",
                  "curate/store", "TrainLock", "pipeline/status", "guardedKey"):
        assert reuse in decomposition
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_repo_hygiene.py -q`
Expected: FAIL with `FileNotFoundError` for `CLAUDE.md`.

- [ ] **Step 3: Write the documents**

`docs/design.md`:

````markdown
# personalised-agents — System Design

What the system is, how its parts fit, and the rules every change keeps.
Read this before changing anything, and `docs/decomposition.md` before
adding a file. Each stage's detailed design lives in
`docs/superpowers/specs/`; this page is the map.

## Purpose

Turn one person's browser history into a LoRA fine-tune of a small open
model (Qwen3.5-4B), and measure honestly whether it beats the base model,
the base model told about the person (the cheat sheet), and a frontier
model. Anyone can run it on their own history; no personal data ever
enters the repo.

## The four phases

| Phase | Steps (commands) | Produces |
|---|---|---|
| **1. Curate data** | `extract` → `enrich --filter` → review domains (curate) → `enrich --confirmed` (or `--recluster`) → `enrich --intent` → review intent (curate) → `enrich --intent` (global card) → review the global card | `data/corpus/`: pages, clusters, profile, trails, intent narratives |
| **2. Prepare evals** | `evaluate --build` → edit `data/eval/draft.yaml` → `evaluate --freeze` → `modal token new` → `evaluate --smoke` → `evaluate` (baselines) | a frozen eval set, baseline answers and verdicts, `report.md` with the pre-training check |
| **3. Train** | `synthesize` → review flagged examples (curate) → `export` → `train` | `data/sft_dataset.jsonl`, `data/models/<run>/adapter/`, `data/models.json` |
| **4. Compare** | `evaluate --smoke` (with the adapter) → `evaluate` | the fine-tuned arm on the arena leaderboard |

`personalised-agents status` (and the app's `pipeline` tab) shows where a
run stands and what to do next.

## Files

```
data/history.jsonl                     extract
data/review/candidate_domains.json     enrich --filter
data/decisions.jsonl                   every review in the app (append-only)
data/corpus/pages/*.json               enrich --confirmed (text + summary)
data/corpus/{clusters.json,profile.md,trails.jsonl}
data/corpus/{intent.jsonl,intent_rejects.jsonl}   enrich --intent
data/sft_candidates.jsonl, synth_rejects.jsonl, holdout.json   synthesize
data/sft_dataset.jsonl, preferences.jsonl          export
data/models.json, data/models/<run>/               train
data/eval/{draft.yaml,draft.manifest.json,evalset.json,answers.jsonl,
           judgments.jsonl,state.json,smoke.json,report.md}   evaluate
```

## Where things run

- **Python does all pipeline work.** Every step is a `personalised-agents
  <stage>` subcommand; `status` derives the pipeline state from the files
  above.
- **The curate app (`web/`, TypeScript) is a local UI.** The browser only
  displays and sends clicks. Its Node server reads and writes review
  decisions and asks `personalised-agents status --json` for pipeline
  state; it never derives pipeline state from `data/` itself. It binds
  127.0.0.1 and checks a per-session token and the Host header.
- **Network calls happen only behind three seams:** `claude_batch`
  (Anthropic), `together_client` (Together), `evaluate/backends` (Modal,
  OpenAI). Nothing else imports a provider SDK.

## Rules every change keeps

**Privacy**
- `data/` is gitignored, and so is `*.jsonl` everywhere. Never commit
  personal data or jsonl fixtures; tests build data in temporary
  directories with `docs.example.com` URLs.
- Nothing leaves the machine before the user approves it. README's "What
  leaves your machine" lists every recipient; add any new one there.
- Secrets come from the environment (or the app's memory) only — never a
  file in this repo, never a log line.

**Money**
- Every paid step prints an estimate and waits for confirmation; `--yes`
  skips the prompt (the app passes it after its own confirmation).
- Never blindly retry a non-idempotent paid call (`train`'s job creation).

**Resumability**
- Long steps save state before each remote call and resume after Ctrl-C:
  `models.json` for training, `state.json` for Claude batches, append-only
  records keyed by eval-set hash and fingerprint for evaluation.
- One process per stage at a time (`TrainLock` with a process name).

**Honesty of the measurement**
- Every Claude request disables thinking (`NO_THINKING`) and asks for
  strict JSON; validators reject anything ungrounded.
- Held-out pages never reach training; the eval set is frozen and hashed
  before the fine-tuned model exists.

**Testing**
- No test makes a network call or reads real data; seams are faked at the
  CLI factories (`make_*_client`, `make_*_generator`), the web server's
  command runner is injected.
- Test first: a failing test for every behaviour and every bug fix.
````

`docs/decomposition.md`:

````markdown
# personalised-agents — Decomposition

Which module owns what, which way imports go, and where new code belongs.
If what you need is listed under "Use this", use it — do not write a
second one.

## Module map

**Shared — `personalised_agents/`**

| Module | Owns |
|---|---|
| `config.py` | `config.yaml` → one frozen dataclass per stage; `require_env` for secrets |
| `cli.py` | the `personalised-agents` dispatcher; each stage registers `add_parser` |
| `claude_batch.py` | the only Anthropic seam: `AnthropicBatchClient` (`submit` / `wait` / `run`), `NO_THINKING` |
| `together_client.py` | the only Together seam: `TogetherFineTuneClient` |

**Stages**

| Package | Owns |
|---|---|
| `extract/` | browser databases → records → sessions → `data/history.jsonl` (chromium, firefox, safari, takeout, discovery, dbcopy, timestamps, sessions, records, pipeline, cli) |
| `enrich/` | privacy filter (`filtering`), domain gate (`gate`), `fetch`, `summarise`, `scoring`, `clusters`, `profile`, `trends`, `trails`; the intent layer (`intent`, `intent_prompts`, `intent_validate`, `intent_run`); `cli` |
| `curate/` | `store.py`: review decisions (append-only, effective = last per item); `cli.py` launches the web app |
| `synthesize/` | `inputs` (corpus bundle, held-out split), `prompts`, `candidates`, `validate`, `generic`, `cli` |
| `export/` | `exporter` (decisions → dataset + preferences), `cli` (`select_from_files`) |
| `train/` | `dataset` (row checks, split, estimate), `runs` (`models.json`, run identity, `TrainLock`), `flow` (phase machine), `cli` |
| `evaluate/` | `store`, `sources`, `evalset`, `batches`, `arms`, `vllm_side`, `modal_app`, `backends`, `runner`, `judge`, `report`, `costs`, `planning`, `cli` |
| `pipeline/` | `snapshot` (facts read from `data/`), `steps` (state rules), `actions` (the command allowlist), `status` (phases, Next, JSON/text), `cli` |

**Web app — `web/` (TypeScript)**

| File | Owns |
|---|---|
| `server/app.ts` | routes |
| `server/security.ts` | Host and token guards |
| `server/queue.ts`, `server/store.ts` | review queues and decisions |
| `server/pipeline.ts` | runs `status --json` (command runner injectable) |
| `server/keys.ts` | which API keys are set — never their values |
| `server/index.ts` | entry point (127.0.0.1) |
| `src/App.tsx` | tabs; `src/<Name>Mode.tsx` one per tab; `src/useReview.ts` review state; `src/api.ts` fetch with the token; `src/keys.ts` keyboard guard |

## Import direction

- A stage imports `config`, the seams, and earlier stages' readers (for
  example `evaluate` imports `synthesize.inputs` and `train.runs`) — never
  a later stage's internals.
- `pipeline/` may import any stage's readers and estimators, read-only;
  no stage imports `pipeline/`.
- Only `evaluate/backends.py` imports `evaluate/modal_app.py`; `modal`,
  `vllm`, `openai`, `anthropic` and `together` are imported only inside the
  seams.
- The web app never imports Python or reads pipeline files: it calls
  `status --json` and (from plan 7b) commands from its action table.

## Use this, don't rebuild it

| Need | Use |
|---|---|
| Call Claude | `claude_batch.AnthropicBatchClient`, with `"thinking": NO_THINKING` in every request |
| Survive an interrupted Claude batch | `evaluate/batches`: `run_batch`, `pending_meta`, `clear_batch` |
| Append-only records that survive a torn line | `evaluate/store`: `append_records`, `read_records`; `EvalPaths` for eval files |
| Atomic JSON state | `evaluate/store`: `save_state`, `load_state` |
| Review decisions | `curate/store` (Python) and `web/server/store.ts` (TypeScript) |
| One process at a time | `train.runs.TrainLock(path, process=...)` |
| A stable id for a payload | `curate.store.item_id` / `canonical_json` (render floats with `repr`) |
| Corpus and the held-out split | `synthesize.inputs.load_bundle`, `is_holdout` |
| Eval inputs, eval plan | `evaluate.sources.load_inputs`, `evaluate.planning.plan_run` |
| Strict JSON from a model | `evaluate.evalset.parse_json_reply` |
| Costs | each stage's estimator: `train.dataset.estimate_cost`, `evaluate.costs` |
| Pipeline state | `pipeline/status` (`build_status`) — never re-derive stage state elsewhere |
| Keyboard shortcuts in the app | `web/src/keys.ts` `guardedKey` |

## Where new code goes

- **A new stage:** `personalised_agents/<stage>/` with `cli.py`
  (`add_parser` / `run`, a factory per seam) and pure modules beside it;
  register it in `cli.py`; add its steps to `pipeline/steps.py` and its
  commands to `pipeline/actions.py`; document it in `docs/design.md` and
  the README.
- **A new provider:** one seam module (like `together_client.py`) or a
  class in an existing seam, constructed only through a CLI factory and
  faked in tests; add it to README's "What leaves your machine".
- **A new review tab:** a queue in `web/server/queue.ts`, a route in
  `app.ts`, verdict rules in `REVIEW_VERDICTS`, a `<Name>Mode.tsx`, and the
  Python reader of those decisions.
- **A new pipeline step:** a function in `pipeline/steps.py` that reads
  `Snapshot` facts, wired into `pipeline/status.py`; test it with preset
  facts.
````

`CLAUDE.md` and `AGENTS.md` (identical):

```markdown
# Working on personalised-agents

Read before changing code:

- `docs/design.md` — what the system is, the four phases, and the rules every change keeps.
- `docs/decomposition.md` — which module owns what, import directions, and what to reuse instead of rebuilding.

Tests — run both before committing:

- `uv run pytest -q`
- `cd web && npm test`

Never commit anything from `data/` or any `*.jsonl` file; tests build their data in temporary directories with `docs.example.com` URLs. Secrets come from the environment only.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_repo_hygiene.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/design.md docs/decomposition.md CLAUDE.md AGENTS.md tests/test_repo_hygiene.py
git commit -m "docs: system design, decomposition, and CLAUDE.md/AGENTS.md for agents"
```

---

### Task 2: `evaluate/planning.py`; `--smoke` records its result

**Files:**
- Create: `personalised_agents/evaluate/planning.py`
- Modify: `personalised_agents/evaluate/cli.py`, `personalised_agents/evaluate/store.py`
- Test: `tests/test_evaluate_cli.py` (append)

**Interfaces:**
- Consumes: `evaluate` modules as they exist (`arms`, `runner`, `judge`, `batches`, `costs`, `sources`, `store`).
- Produces:
  - `planning.Context` (dataclass: `arms`, `adapter`, `skipped`, `excluded`, `contamination_note`); `load_context(config, evalset) -> Context`.
  - `planning.RunPlan` (dataclass: `evalset`, `ctx`, `answers`, `plan`, `battles`, `checks`, `pending_judge`, `vllm_count`, `gpt_count`, `estimate`; property `has_work`); `plan_run(config, paths, evalset, *, gpt_available: bool) -> RunPlan`.
  - `EvalPaths.smoke` → `root / "smoke.json"`; `evaluate --smoke` writes `{"passed": bool, "adapter_sha256": str | None, "at": str}` there after it runs (not when declined).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_evaluate_cli.py` (add `from personalised_agents.config import load_config`, `from personalised_agents.evaluate.evalset import load_evalset`, `from personalised_agents.evaluate.planning import plan_run`, `from personalised_agents.evaluate.store import EvalPaths` to its imports):

```python
# -- planning and smoke records ------------------------------------------------

def test_plan_run_counts_what_a_run_would_do(env):
    build_and_freeze(env)
    config = load_config(env.config)
    paths = EvalPaths(env.eval)
    evalset = load_evalset(paths.evalset)
    run = plan_run(config, paths, evalset, gpt_available=False)
    assert set(run.plan) == {"base", "cheatsheet"}
    assert (run.vllm_count, run.gpt_count) == (24, 0)
    assert run.ctx.skipped["gpt"] == "OPENAI_API_KEY is not set"
    assert (len(run.battles), len(run.checks)) == (24, 4)
    assert run.has_work and run.estimate.total > 0
    assert evaluate(env, "--yes") == 0
    assert not plan_run(config, paths, evalset, gpt_available=False).has_work


def test_smoke_records_a_pass(env):
    assert evaluate(env, "--smoke", "--yes") == 0
    record = json.loads((env.eval / "smoke.json").read_text())
    assert record["passed"] is True and record["adapter_sha256"] is None and record["at"]


def test_smoke_records_a_failure_with_the_adapter(env):
    add_adapter(env)
    env.vllm = FakeGenerator("vllm", ignore_adapter=True)
    assert evaluate(env, "--smoke", "--yes") == 1
    record = json.loads((env.eval / "smoke.json").read_text())
    assert record["passed"] is False and len(record["adapter_sha256"]) == 64


def test_declined_smoke_records_nothing(env, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda question: "n")
    assert evaluate(env, "--smoke") == 0
    assert not (env.eval / "smoke.json").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_evaluate_cli.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'personalised_agents.evaluate.planning'`.

- [ ] **Step 3: Write the implementation**

`personalised_agents/evaluate/planning.py`:

```python
"""What an `evaluate` run would do, without doing it: the arms, which
answers are missing, which battles and recall checks are unjudged, what is
already in flight, and the estimate. Shared by the evaluate CLI and
`personalised-agents status`."""

from __future__ import annotations

from dataclasses import dataclass

from personalised_agents.config import Config
from personalised_agents.evaluate.arms import (
    VLLM,
    AdapterInfo,
    Arm,
    build_arms,
    cheatsheet_text,
    current_adapter,
)
from personalised_agents.evaluate.backends import GenRequest
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.evaluate.costs import RunEstimate, estimate_run
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.judge import (
    Battle,
    done_keys,
    pending_keys,
    plan_battles,
    plan_confab,
)
from personalised_agents.evaluate.runner import (
    contaminated_items,
    current_answers,
    plan_generation,
    read_user_turns,
    training_files,
)
from personalised_agents.evaluate.sources import load_inputs
from personalised_agents.evaluate.store import EvalPaths, read_records


@dataclass
class Context:
    arms: list[Arm]
    adapter: AdapterInfo | None
    skipped: dict[str, str]
    excluded: set[str]
    contamination_note: str | None


def load_context(config: Config, evalset: Evalset) -> Context:
    inputs = load_inputs(config.enrich.corpus_dir, config.enrich.decisions_path,
                         holdout_fraction=config.synthesize.holdout_fraction)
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


@dataclass
class RunPlan:
    evalset: Evalset
    ctx: Context
    answers: dict
    plan: dict[str, list[GenRequest]]
    battles: list[Battle]
    checks: list[tuple[str, str, str]]
    pending_judge: dict
    vllm_count: int
    gpt_count: int
    estimate: RunEstimate

    @property
    def has_work(self) -> bool:
        return bool(self.plan or self.battles or self.checks)


def plan_run(config: Config, paths: EvalPaths, evalset: Evalset, *, gpt_available: bool) -> RunPlan:
    e = config.evaluate
    ctx = load_context(config, evalset)
    if not gpt_available:
        ctx.skipped["gpt"] = "OPENAI_API_KEY is not set"
    by_name = {arm.name: arm for arm in ctx.arms}
    answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
    plan = plan_generation(evalset, ctx.arms, answers, skip=set(ctx.skipped))
    vllm_count = sum(len(r) for name, r in plan.items() if by_name[name].backend == VLLM)
    gpt_count = len(plan.get("gpt", []))

    projected = dict(answers)
    for name, requests in plan.items():
        for request in requests:
            projected[(request.key.split("|", 1)[0], name)] = {"text": ""}
    done_battles, done_checks = done_keys(read_records(paths.judgments), evalset.sha256, e.judge_model)
    # A batch an interrupted run left pending is already paid for: collect it,
    # never re-plan or re-price it.
    pending_judge = pending_meta(paths.state, "judge") or {}
    in_flight_battles, in_flight_checks = pending_keys(pending_judge)
    battles = plan_battles(evalset, projected, ctx.arms, excluded={"finetuned": ctx.excluded},
                           done=done_battles | in_flight_battles)
    checks = plan_confab(evalset, projected, ctx.arms, done=done_checks | in_flight_checks)
    estimate = estimate_run(vllm_answers=vllm_count, gpt_answers=gpt_count,
                            battles=len(battles), confab_checks=len(checks), config=e)
    return RunPlan(evalset, ctx, answers, plan, battles, checks, pending_judge,
                   vllm_count, gpt_count, estimate)
```

In `personalised_agents/evaluate/store.py`, add to `EvalPaths` after `report`:

```python
    @property
    def smoke(self) -> Path:
        return self.root / "smoke.json"
```

In `personalised_agents/evaluate/cli.py`:

1. Delete the `Context` dataclass and `_context` function, and import their replacements:

```python
from personalised_agents.evaluate.planning import Context, load_context, plan_run
```

2. Replace the imports that only the planning code used. The import block for `arms` becomes:

```python
from personalised_agents.evaluate.arms import (
    OPENAI,
    VLLM,
    AdapterInfo,
    build_arms,
    current_adapter,
    messages_for,
    strip_think,
)
```

the `judge` import becomes:

```python
from personalised_agents.evaluate.judge import build_judge_batch, done_keys, judgment_records, plan_battles, plan_confab
```

the `runner` import becomes:

```python
from personalised_agents.evaluate.runner import current_answers, request_seed, run_generation
```

the `costs` import becomes `from personalised_agents.evaluate.costs import estimate_drafting`, and the `store` import adds `save_state`:

```python
from personalised_agents.evaluate.store import EvalPaths, append_records, read_records, save_state
```

3. Replace the body of `_evaluate` from `client = make_batch_client(config)` down to (not including) `if plan:` with:

```python
    client = make_batch_client(config)
    run = plan_run(config, paths, evalset,
                   gpt_available=bool(os.environ.get("OPENAI_API_KEY", "").strip()))
    ctx, plan, battles, checks = run.ctx, run.plan, run.battles, run.checks
    if run.vllm_count and not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1

    for name, reason in ctx.skipped.items():
        print(f"Skipping the {name} arm: {reason}.")
    if ctx.contamination_note:
        print(f"Note: {ctx.contamination_note}.")
    if ctx.excluded:
        print(f"{len(ctx.excluded)} question(s) closely match a training question and are left "
              "out of the fine-tuned arm's battles.")
    if run.has_work:
        estimate = run.estimate
        print(f"Eval set {evalset.sha256[:12]}: {len(evalset.items)} questions.")
        for name, requests in plan.items():
            print(f"  generate {len(requests):>4} answers: {name}")
        print(f"  judge    {len(battles):>4} battles + {len(checks)} recall checks ({e.judge_model})")
        print(f"Cost: ~${estimate.total:.2f} (Modal ~${estimate.modal_usd:.2f}, OpenAI "
              f"~${estimate.gpt_usd:.2f}, Claude ~${estimate.judge_usd:.2f}; an estimate)")
        destinations = []
        if run.vllm_count:
            extra = "".join([", the cheat sheet" if "cheatsheet" in plan else "",
                             ", your adapter (deleted after the run)" if "finetuned" in plan else ""])
            destinations.append(f"Modal: questions{extra}")
        if run.gpt_count:
            destinations.append("OpenAI: questions")
        if battles or checks:
            destinations.append("Anthropic: questions, ground truth and answers")
        print("Sends to " + "; ".join(destinations) + ".")
        if run.pending_judge:
            print("Also collecting the Claude batch an interrupted run left pending "
                  "(already paid for).")
        if not args.yes and not _confirm("Go ahead? [y/N] "):
            print("Nothing sent.")
            return 0
    elif run.pending_judge:
        print("Collecting the Claude batch an interrupted run left pending (already paid for).")
    else:
        print("Nothing new to generate or judge.")
```

(The `clear_modal_leftover(paths.state)` call stays immediately above `client = ...`; the trailing `if plan: _generate(...)`, `_judge(...)`, `return _write_report(...)` stay unchanged.)

4. In `_report_only`, replace `_context(config, evalset)` with `load_context(config, evalset)`.

5. In `_smoke`, record the outcome just before the final `print("Smoke test passed." ...)`:

```python
    save_state(paths.smoke, {
        "passed": ok,
        "adapter_sha256": adapter.sha256 if adapter is not None else None,
        "at": _now(),
    })
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_evaluate_cli.py tests/test_eval_*.py -q`
Expected: PASS (every existing evaluate test unchanged, plus the four new ones).

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/evaluate/planning.py personalised_agents/evaluate/cli.py personalised_agents/evaluate/store.py tests/test_evaluate_cli.py
git commit -m "refactor(evaluate): planning module shared with status; --smoke records its result"
```

---

### Task 3: `export.select_from_files`

**Files:**
- Modify: `personalised_agents/export/cli.py`
- Test: `tests/test_export.py` (append)

**Interfaces:**
- Consumes: `export.exporter.select`, `synthesize.inputs.load_bundle`, `vetoed_page_ids`, `synthesize.candidates.read_candidates`, `curate.store.load_effective_decisions`.
- Produces: `select_from_files(candidates_path, corpus_dir, decisions_path, *, holdout_fraction: float) -> ExportResult | None` (None when there are no candidates). `export`'s `run` uses it.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_export.py`:

```python
def test_select_from_files_counts_what_export_would_do(tmp_path):
    from personalised_agents.export.cli import select_from_files
    from personalised_agents.synthesize.candidates import write_candidates

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    write_candidates([cand(flags=["low-grounding"]), cand(answer=LONG + " More.")], tmp_path / "cands.jsonl")
    result = select_from_files(tmp_path / "cands.jsonl", corpus, tmp_path / "decisions.jsonl",
                               holdout_fraction=0)
    assert result.counts["needs_review"] == 1
    assert result.counts["auto_accepted"] == 1
    assert select_from_files(tmp_path / "none.jsonl", corpus, tmp_path / "decisions.jsonl",
                             holdout_fraction=0) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_export.py -q -k select_from_files`
Expected: FAIL with `ImportError: cannot import name 'select_from_files'`.

- [ ] **Step 3: Write the implementation**

In `personalised_agents/export/cli.py`, add (with `ExportResult` imported from `personalised_agents.export.exporter` beside `select`):

```python
def select_from_files(
    candidates_path: str | Path,
    corpus_dir: str | Path,
    decisions_path: str | Path,
    *,
    holdout_fraction: float,
) -> ExportResult | None:
    """What export would keep, edit, drop or still need reviewed — read from
    the files, written nowhere. Also used by `personalised-agents status`."""
    candidates = read_candidates(candidates_path)
    if not candidates:
        return None
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    pages_by_id = {p.page_id: p for p in bundle.pages}
    veto_ids = vetoed_page_ids(corpus_dir, decisions_path)
    narratives = list(bundle.cluster_narratives.values())
    if bundle.global_narrative:
        narratives.append(bundle.global_narrative)
    decisions = load_effective_decisions(decisions_path)
    return select(candidates, decisions, pages_by_id, vetoed_page_ids=veto_ids, narratives=narratives)
```

and replace the start of `run` (from `candidates = read_candidates(...)` through `result = select(...)`) with:

```python
    candidates_path = Path(args.candidates or synth.candidates_path)
    result = select_from_files(candidates_path, args.corpus_dir, args.decisions,
                               holdout_fraction=synth.holdout_fraction)
    if result is None:
        print(f"No candidates at {candidates_path}; run synthesize first.", file=sys.stderr)
        return 1
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_export.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/export/cli.py tests/test_export.py
git commit -m "refactor(export): select_from_files, shared with status"
```

---

### Task 4: `pipeline/actions.py` — the command allowlist

**Files:**
- Create: `personalised_agents/pipeline/__init__.py` (empty), `personalised_agents/pipeline/actions.py`
- Test: `tests/test_pipeline_actions.py`

**Interfaces:**
- Consumes: `personalised_agents.cli.build_parser` (test only).
- Produces: `KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "together": "TOGETHER_API_KEY", "openai": "OPENAI_API_KEY"}`; `Action` (frozen: `id, label, argv: tuple[str, ...], keys: tuple[str, ...] = (), sends = "nothing (local)", cost = "free", confirm_flag: str | None = None, module = "personalised_agents.cli"`; property `command`; `to_dict(cost: str | None = None) -> dict`); `ACTIONS: dict[str, Action]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_pipeline_actions.py`:

```python
from personalised_agents.cli import build_parser
from personalised_agents.pipeline.actions import ACTIONS, KEY_ENV

PROMPTING = {"evaluate-build", "evaluate-rebuild", "evaluate-smoke", "evaluate-run", "train"}


def test_every_action_is_a_real_command_that_accepts_its_confirm_flag():
    parser = build_parser()
    for action in ACTIONS.values():
        if action.module != "personalised_agents.cli":
            continue
        args = list(action.argv) + ([action.confirm_flag] if action.confirm_flag else [])
        parsed = parser.parse_args(args)
        assert parsed.command == action.argv[0], action.id


def test_confirm_flags_are_exactly_the_prompting_commands():
    assert {a.id for a in ACTIONS.values() if a.confirm_flag} == PROMPTING
    assert all(a.confirm_flag == "--yes" for a in ACTIONS.values() if a.confirm_flag)


def test_keys_name_known_secrets_and_paid_actions_say_what_they_send():
    for action in ACTIONS.values():
        assert set(action.keys) <= set(KEY_ENV), action.id
        if action.keys:
            assert action.sends != "nothing (local)", action.id


def test_commands_are_what_a_person_types():
    assert ACTIONS["enrich-intent"].command == "uv run personalised-agents enrich --intent"
    assert ACTIONS["evaluate-run"].command == "uv run personalised-agents evaluate"
    assert ACTIONS["modal-connect"].command == "uv run modal token new"


def test_to_dict_carries_everything_the_tab_needs_and_a_cost_override():
    data = ACTIONS["train"].to_dict(cost="~$4.00")
    assert data == {
        "id": "train", "label": "Train the adapter on Together", "argv": ["train"],
        "module": "personalised_agents.cli", "confirm_flag": "--yes", "keys": ["together"],
        "sends": "the exported training set → Together (deleted after training)",
        "cost": "~$4.00", "command": "uv run personalised-agents train",
    }
    assert ACTIONS["export"].to_dict()["cost"] == "free"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline_actions.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.pipeline'`.

- [ ] **Step 3: Write the implementation**

Create an empty `personalised_agents/pipeline/__init__.py`.

`personalised_agents/pipeline/actions.py`:

```python
"""The fixed list of commands the pipeline may offer. A browser click only
ever names an action id; the command line comes from this table."""

from __future__ import annotations

from dataclasses import dataclass

KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "together": "TOGETHER_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    argv: tuple[str, ...]
    keys: tuple[str, ...] = ()
    sends: str = "nothing (local)"
    cost: str = "free"
    confirm_flag: str | None = None
    module: str = "personalised_agents.cli"

    @property
    def command(self) -> str:
        """What a person types; the app adds confirm_flag itself after its
        own confirmation."""
        if self.module == "personalised_agents.cli":
            return " ".join(["uv run personalised-agents", *self.argv])
        return " ".join(["uv run", self.module, *self.argv])

    def to_dict(self, cost: str | None = None) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "argv": list(self.argv),
            "module": self.module,
            "confirm_flag": self.confirm_flag,
            "keys": list(self.keys),
            "sends": self.sends,
            "cost": cost or self.cost,
            "command": self.command,
        }


ACTIONS: dict[str, Action] = {
    action.id: action
    for action in (
        Action("extract", "Read your browser history", ("extract",)),
        Action("enrich-filter", "List candidate domains", ("enrich", "--filter")),
        Action("enrich-confirmed", "Fetch and summarise kept pages", ("enrich", "--confirmed"),
               keys=("anthropic",), sends="text of pages on kept domains → Anthropic", cost="~$1–9"),
        Action("enrich-recluster", "Cluster your pages", ("enrich", "--recluster"),
               keys=("anthropic",), sends="page titles → Anthropic (cluster labels)", cost="cents"),
        Action("enrich-intent", "Write intent narratives", ("enrich", "--intent"),
               keys=("anthropic",),
               sends="cluster evidence (titles, trails, dwell, dates) → Anthropic", cost="under $1"),
        Action("evaluate-build", "Draft the eval set", ("evaluate", "--build"),
               keys=("anthropic",), sends="source page summaries and your global narrative → Anthropic",
               cost="under $1", confirm_flag="--yes"),
        Action("evaluate-rebuild", "Draft a new eval set", ("evaluate", "--build", "--force"),
               keys=("anthropic",), sends="source page summaries and your global narrative → Anthropic",
               cost="under $1", confirm_flag="--yes"),
        Action("evaluate-freeze", "Freeze the eval set", ("evaluate", "--freeze")),
        Action("evaluate-refreeze", "Re-freeze the eval set", ("evaluate", "--freeze", "--force")),
        Action("modal-connect", "Connect Modal", ("token", "new"),
               sends="opens your browser to log in to Modal", module="modal"),
        Action("evaluate-smoke", "Run the smoke test", ("evaluate", "--smoke"),
               sends="two test questions (and your adapter, deleted after) → Modal",
               cost="a few cents", confirm_flag="--yes"),
        Action("evaluate-run", "Run the arena", ("evaluate",), keys=("anthropic",),
               sends="questions, cheat sheet and adapter → Modal; questions → OpenAI; answers → Anthropic",
               cost="a few dollars", confirm_flag="--yes"),
        Action("synthesize", "Synthesize training examples", ("synthesize",), keys=("anthropic",),
               sends="page texts and your narratives → Anthropic", cost="a few dollars"),
        Action("export", "Export the training set", ("export",)),
        Action("train", "Train the adapter on Together", ("train",), keys=("together",),
               sends="the exported training set → Together (deleted after training)",
               cost="about $4", confirm_flag="--yes"),
    )
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline_actions.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/pipeline/__init__.py personalised_agents/pipeline/actions.py tests/test_pipeline_actions.py
git commit -m "feat(pipeline): the action table — fixed commands, keys, what they send"
```

---

### Task 5: `Snapshot` and the phase-1 steps

**Files:**
- Create: `personalised_agents/pipeline/snapshot.py`, `personalised_agents/pipeline/steps.py`, `tests/pipeline_fakes.py`
- Test: `tests/test_pipeline_steps.py`

**Interfaces:**
- Consumes: `KEY_ENV` (Task 4); `curate.store`, `enrich.gate.read_candidates`, `enrich.fetch.load_pages`, `enrich.clusters.load_clusters`, `enrich.intent` (`read_intent`, `effective_narratives`, `undecided_intent`, `global_bundle`, `intent_id`), `evaluate.backends.modal_configured`, `evaluate.store` (`EvalPaths`, `read_records`).
- Produces:
  - `Snapshot(config, *, environ=None, home=None, facts=None)`; attributes `config`, `environ`, `home`, `history_path`, `domains_path`, `corpus_dir`, `decisions_path`, `intent_path`, `clusters_path`, `candidates_path`, `dataset_path`, `eval_paths`; `mtime(path) -> float | None` (static); `has_key(name) -> bool`; cached facts `modal_ready`, `history_count`, `domain_candidates`, `decisions`, `kept_domains`, `pages`, `clusters`, `intent_records`, `intent_rejects` (custom ids of the last intent run's failures). `facts` presets any cached fact.
  - `steps.ACTIONABLE = ("review", "ready", "stale")`; `Step` (dataclass: `id, title, state, summary="", blocked_by=[], tab=None, hint=None, actions=[]`; `to_dict()`); `extract_step(s)`, `domains_step(s)`, `corpus_step(s)`, `intent_step(s)`, `global_step(s, intent: Step)`.
  - `tests/pipeline_fakes.py`: `make_config(root) -> Config` (every path under `root/data`), `snap(config, root, *, keys=("anthropic",), **facts) -> Snapshot`, `write_lines(path, n)`, `write_domains(config, domains)`, `touch_later(path, seconds=10)`, `cluster_record(cid)`, `global_record(intent_id)`, `decision(item_id, verdict, mode="intent")`.

- [ ] **Step 1: Write the test helpers**

`tests/pipeline_fakes.py`:

```python
"""Builders for pipeline tests: a config whose every path is under a temp
root, a Snapshot with preset facts, and small file writers. No network,
no real data."""

from __future__ import annotations

import json
import os
from pathlib import Path

from personalised_agents.config import load_config
from personalised_agents.curate.store import Decision
from personalised_agents.enrich.intent import IntentRecord
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot


def make_config(root: Path):
    data = root / "data"

    def q(name: str) -> str:
        return json.dumps(str(data / name))

    path = root / "config.yaml"
    path.write_text(
        "extract:\n"
        f"  output_path: {q('history.jsonl')}\n"
        "enrich:\n"
        f"  decisions_path: {q('decisions.jsonl')}\n"
        f"  review_dir: {q('review')}\n"
        f"  corpus_dir: {q('corpus')}\n"
        "synthesize:\n"
        f"  candidates_path: {q('sft_candidates.jsonl')}\n"
        f"  rejects_path: {q('synth_rejects.jsonl')}\n"
        f"  holdout_path: {q('holdout.json')}\n"
        f"  dataset_path: {q('sft_dataset.jsonl')}\n"
        f"  preferences_path: {q('preferences.jsonl')}\n"
        "train:\n"
        f"  models_path: {q('models.json')}\n"
        f"  models_dir: {q('models')}\n"
        "evaluate:\n"
        f"  eval_dir: {q('eval')}\n",
        encoding="utf-8",
    )
    return load_config(path)


def snap(config, root: Path, *, keys=("anthropic",), **facts) -> Snapshot:
    environ = {KEY_ENV[name]: "set" for name in keys}
    return Snapshot(config, environ=environ, home=root, facts=facts)


def write_lines(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(n)), encoding="utf-8")


def write_domains(config, domains) -> None:
    path = Path(config.enrich.review_dir) / "candidate_domains.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "generated_at": "2026-10-24T00:00:00+00:00",
        "domains": [{"domain": d, "visit_count": 1, "url_count": 1} for d in domains],
    }), encoding="utf-8")


def touch_later(path: Path, seconds: float = 10) -> None:
    when = path.stat().st_mtime + seconds
    os.utime(path, (when, when))


def cluster_record(cid: int) -> IntentRecord:
    return IntentRecord(
        intent_id=f"intent-{cid}", kind="cluster", cluster_id=cid, label=f"Label {cid}",
        active=True, since="2026-06", stage="exploring",
        narrative=f"You read about topic {cid} [tag {cid}].", evidence_tags=(f"tag {cid}",),
    )


def global_record(intent_id: str) -> IntentRecord:
    return IntentRecord(
        intent_id=intent_id, kind="global", cluster_id=None, label="Right now",
        active=True, since="2026-06", stage="exploring",
        narrative="You are settling in [tag 0].", evidence_tags=("tag 0",),
    )


def decision(item_id: str, verdict: str, mode: str = "intent") -> Decision:
    return Decision(item_id=item_id, mode=mode, verdict=verdict, ts="2026-10-24T00:00:00+00:00")
```

- [ ] **Step 2: Write the failing tests**

`tests/test_pipeline_steps.py`:

```python
from pathlib import Path

from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import global_bundle, intent_id, write_intent
from personalised_agents.pipeline.steps import (
    Step,
    corpus_step,
    domains_step,
    extract_step,
    global_step,
    intent_step,
)
from tests.eval_fakes import page
from tests.pipeline_fakes import (
    cluster_record,
    decision,
    global_record,
    make_config,
    snap,
    touch_later,
    write_domains,
    write_lines,
)

CLUSTERS = [Cluster(0, "A", (), (), 0), Cluster(1, "B", (), (), 0)]


# -- phase 1: curate data --------------------------------------------------------

def test_extract_is_ready_until_history_exists(tmp_path):
    config = make_config(tmp_path)
    step = extract_step(snap(config, tmp_path))
    assert (step.state, step.actions) == ("ready", ["extract"])
    write_lines(Path(config.extract.output_path), 3)
    step = extract_step(snap(config, tmp_path))
    assert (step.state, step.summary) == ("done", "3 visits")


def test_domains_steps(tmp_path):
    config = make_config(tmp_path)
    assert domains_step(snap(config, tmp_path, history_count=None)).state == "blocked"
    assert domains_step(snap(config, tmp_path, history_count=5)).actions == ["enrich-filter"]
    two = ["a.example.com", "b.example.com"]
    review = domains_step(snap(config, tmp_path, history_count=5, domain_candidates=two, kept_domains=0))
    assert (review.state, review.tab, review.summary) == ("review", "domains", "2 domains to review")
    done = domains_step(snap(config, tmp_path, history_count=5, domain_candidates=two, kept_domains=1))
    assert (done.state, done.summary) == ("done", "1 kept of 2")


def test_domains_are_stale_when_history_is_newer(tmp_path):
    config = make_config(tmp_path)
    write_domains(config, ["a.example.com"])
    history = Path(config.extract.output_path)
    write_lines(history, 2)
    touch_later(history)
    step = domains_step(snap(config, tmp_path, kept_domains=1))
    assert (step.state, step.actions) == ("stale", ["enrich-filter"])


def test_corpus_steps(tmp_path):
    config = make_config(tmp_path)
    assert corpus_step(snap(config, tmp_path, kept_domains=0)).blocked_by == ["kept domains (review the domains tab)"]
    assert corpus_step(snap(config, tmp_path, kept_domains=3, pages=[])).actions == ["enrich-confirmed"]
    no_key = corpus_step(snap(config, tmp_path, keys=(), kept_domains=3, pages=[]))
    assert no_key.state == "blocked" and "ANTHROPIC_API_KEY" in no_key.blocked_by[0]
    summarised = [page("https://docs.example.com/a", summary="S")]
    unsummarised = corpus_step(snap(config, tmp_path, kept_domains=3,
                                    pages=[page("https://docs.example.com/b", summary=None)]))
    assert (unsummarised.actions, unsummarised.summary) == (["enrich-confirmed"], "1 page still to summarise")
    unclustered = corpus_step(snap(config, tmp_path, kept_domains=3, pages=summarised, clusters=[]))
    assert unclustered.actions == ["enrich-recluster"]
    done = corpus_step(snap(config, tmp_path, kept_domains=3, pages=summarised, clusters=CLUSTERS[:1]))
    assert (done.state, done.summary) == ("done", "1 page · 1 cluster")


def test_intent_steps(tmp_path):
    config = make_config(tmp_path)
    assert intent_step(snap(config, tmp_path, clusters=[])).state == "blocked"
    assert intent_step(snap(config, tmp_path, clusters=CLUSTERS, intent_records=[])).actions == ["enrich-intent"]
    records = [cluster_record(0), cluster_record(1)]
    base = dict(clusters=CLUSTERS, intent_records=records, intent_rejects=[])
    review = intent_step(snap(config, tmp_path, decisions={}, **base))
    assert (review.state, review.tab, review.summary) == ("review", "intent", "2 of 2 to review")
    decided = {"intent-0": decision("intent-0", "keep"), "intent-1": decision("intent-1", "reject")}
    done = intent_step(snap(config, tmp_path, decisions=decided, **base))
    assert (done.state, done.summary) == ("done", "1 kept of 2")
    retry = intent_step(snap(config, tmp_path, decisions=decided, clusters=CLUSTERS,
                             intent_records=records, intent_rejects=["intent-cluster-2"]))
    assert (retry.state, retry.actions) == ("ready", ["enrich-intent"])
    rejected = {k: decision(k, "reject") for k in ("intent-0", "intent-1")}
    assert intent_step(snap(config, tmp_path, decisions=rejected, **base)).state == "review"


def test_intent_is_stale_when_clusters_changed(tmp_path):
    config = make_config(tmp_path)
    corpus = Path(config.enrich.corpus_dir)
    write_clusters(CLUSTERS[:1], corpus / "clusters.json")
    write_intent([cluster_record(0)], corpus / "intent.jsonl")
    touch_later(corpus / "clusters.json")
    step = intent_step(snap(config, tmp_path))
    assert (step.state, step.actions) == ("stale", ["enrich-intent"])


def test_global_card_steps(tmp_path):
    config = make_config(tmp_path)
    intent_done = Step("intent", "intent", "done")
    assert global_step(snap(config, tmp_path), Step("intent", "intent", "review")).state == "blocked"
    records = [cluster_record(0)]
    keep = {"intent-0": decision("intent-0", "keep")}
    ready = global_step(snap(config, tmp_path, intent_records=records, decisions=keep, intent_rejects=[]),
                        intent_done)
    assert (ready.state, ready.actions, ready.summary) == ("ready", ["enrich-intent"], "not drafted yet")
    failed = global_step(snap(config, tmp_path, intent_records=records, decisions=keep,
                              intent_rejects=["intent-global"]), intent_done)
    assert failed.summary == "the last draft failed validation — re-run to retry"
    gid = intent_id(global_bundle([records[0].narrative]))
    card = [*records, global_record(gid)]
    review = global_step(snap(config, tmp_path, intent_records=card, decisions=keep), intent_done)
    assert (review.state, review.tab) == ("review", "intent")
    accepted = global_step(snap(config, tmp_path, intent_records=card,
                                decisions={**keep, gid: decision(gid, "keep")}), intent_done)
    assert accepted.state == "done"
    rejected = global_step(snap(config, tmp_path, intent_records=card,
                                decisions={**keep, gid: decision(gid, "reject")}), intent_done)
    assert (rejected.state, rejected.tab) == ("review", "intent")
    assert rejected.summary.startswith("rejected")
    old = global_step(snap(config, tmp_path, intent_records=[*records, global_record("0" * 64)],
                           decisions=keep), intent_done)
    assert (old.state, old.actions) == ("stale", ["enrich-intent"])
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.pipeline.snapshot'`.

- [ ] **Step 4: Write the implementation**

`personalised_agents/pipeline/snapshot.py`:

```python
"""Facts about a pipeline run, read lazily from data/ and the environment.
Every fact is a cached_property, so a test (or a caller that already knows
something) can preset any of them: Snapshot(config, facts={...})."""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from typing import Mapping

from personalised_agents.config import Config
from personalised_agents.curate.store import Decision, load_effective_decisions
from personalised_agents.enrich.clusters import Cluster, load_clusters
from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.gate import read_candidates
from personalised_agents.enrich.intent import IntentRecord, read_intent
from personalised_agents.evaluate.backends import modal_configured
from personalised_agents.evaluate.store import EvalPaths, read_records
from personalised_agents.pipeline.actions import KEY_ENV


class Snapshot:
    def __init__(
        self,
        config: Config,
        *,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
        facts: Mapping[str, object] | None = None,
    ) -> None:
        self.config = config
        self.environ = os.environ if environ is None else environ
        self.home = home
        self.history_path = Path(config.extract.output_path)
        self.domains_path = Path(config.enrich.review_dir) / "candidate_domains.json"
        self.corpus_dir = Path(config.enrich.corpus_dir)
        self.decisions_path = Path(config.enrich.decisions_path)
        self.intent_path = self.corpus_dir / "intent.jsonl"
        self.clusters_path = self.corpus_dir / "clusters.json"
        self.candidates_path = Path(config.synthesize.candidates_path)
        self.dataset_path = Path(config.synthesize.dataset_path)
        self.eval_paths = EvalPaths(Path(config.evaluate.eval_dir))
        for name, value in (facts or {}).items():
            self.__dict__[name] = value  # presets a cached_property

    @staticmethod
    def mtime(path: str | Path) -> float | None:
        try:
            return Path(path).stat().st_mtime
        except FileNotFoundError:
            return None

    @staticmethod
    def count_lines(path: str | Path) -> int | None:
        path = Path(path)
        if not path.exists():
            return None
        with path.open("rb") as handle:
            return sum(1 for line in handle if line.strip())

    def has_key(self, name: str) -> bool:
        return bool(self.environ.get(KEY_ENV[name], "").strip())

    @cached_property
    def modal_ready(self) -> bool:
        return modal_configured(self.environ, self.home)

    # -- phase 1 -------------------------------------------------------------

    @cached_property
    def history_count(self) -> int | None:
        return self.count_lines(self.history_path)

    @cached_property
    def domain_candidates(self) -> list[str] | None:
        return read_candidates(self.domains_path) if self.domains_path.exists() else None

    @cached_property
    def decisions(self) -> dict[str, Decision]:
        return load_effective_decisions(self.decisions_path)

    @cached_property
    def kept_domains(self) -> int:
        return sum(1 for d in self.decisions.values() if d.mode == "domains" and d.verdict == "keep")

    @cached_property
    def pages(self) -> list[PageRecord]:
        return load_pages(self.corpus_dir / "pages")

    @cached_property
    def clusters(self) -> list[Cluster]:
        return load_clusters(self.clusters_path)

    @cached_property
    def intent_records(self) -> list[IntentRecord]:
        return read_intent(self.intent_path)

    @cached_property
    def intent_rejects(self) -> list[str]:
        """Custom ids that failed validation in the last enrich --intent run."""
        return [str(r.get("custom_id", "")) for r in read_records(self.corpus_dir / "intent_rejects.jsonl")]
```

`personalised_agents/pipeline/steps.py`:

```python
"""The state rules for every step of the four phases (spec §2). Each
function reads Snapshot facts and returns a Step; none writes anything or
reaches a network."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from personalised_agents.enrich.intent import (
    effective_narratives,
    global_bundle,
    intent_id,
    undecided_intent,
)
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot

ACTIONABLE = ("review", "ready", "stale")


@dataclass
class Step:
    id: str
    title: str
    state: str
    summary: str = ""
    blocked_by: list[str] = field(default_factory=list)
    tab: str | None = None
    hint: str | None = None
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _n(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


def _blocked(step_id: str, title: str, *needs: str, summary: str = "") -> Step:
    return Step(step_id, title, "blocked", summary=summary, blocked_by=list(needs))


def _with_key(s: Snapshot, step_id: str, title: str, state: str, action: str, key: str,
              summary: str) -> Step:
    """A runnable step, or blocked on the API key its action needs."""
    if not s.has_key(key):
        return _blocked(step_id, title, f"{KEY_ENV[key]} (set it in your shell or the app)",
                        summary=summary)
    return Step(step_id, title, state, summary=summary, actions=[action])


def _newer(s: Snapshot, path, than) -> bool:
    return (s.mtime(path) or 0) > (s.mtime(than) or 0)


# -- phase 1: curate data ---------------------------------------------------------

def extract_step(s: Snapshot) -> Step:
    count = s.history_count
    if count is None:
        return Step("extract", "extract", "ready", summary="no browser history read yet",
                    actions=["extract"])
    return Step("extract", "extract", "done", summary=_n(count, "visit"))


def domains_step(s: Snapshot) -> Step:
    title = "domains"
    if s.history_count is None:
        return _blocked("domains", title, "browser history (extract)")
    candidates = s.domain_candidates
    if candidates is None:
        return Step("domains", title, "ready", summary="candidate domains not listed yet",
                    actions=["enrich-filter"])
    if _newer(s, s.history_path, s.domains_path):
        return Step("domains", title, "stale", summary="history is newer than the domain list",
                    actions=["enrich-filter"])
    if s.kept_domains == 0:
        return Step("domains", title, "review", summary=f"{_n(len(candidates), 'domain')} to review",
                    tab="domains")
    return Step("domains", title, "done", summary=f"{s.kept_domains:,} kept of {len(candidates):,}",
                tab="domains")


def corpus_step(s: Snapshot) -> Step:
    title = "corpus"
    if s.kept_domains == 0:
        return _blocked("corpus", title, "kept domains (review the domains tab)")
    pages = s.pages
    if not pages:
        return _with_key(s, "corpus", title, "ready", "enrich-confirmed", "anthropic",
                         "kept domains not fetched yet")
    unsummarised = [p for p in pages if p.status == "ok" and not p.summary]
    if unsummarised:
        return _with_key(s, "corpus", title, "ready", "enrich-confirmed", "anthropic",
                         f"{_n(len(unsummarised), 'page')} still to summarise")
    if not s.clusters:
        return _with_key(s, "corpus", title, "ready", "enrich-recluster", "anthropic",
                         f"{_n(len(pages), 'page')} · no clusters yet")
    return Step("corpus", title, "done",
                summary=f"{_n(len(pages), 'page')} · {_n(len(s.clusters), 'cluster')}")


def intent_step(s: Snapshot) -> Step:
    title = "intent"
    if not s.clusters:
        return _blocked("intent", title, "clusters (corpus)")
    records = [r for r in s.intent_records if r.kind == "cluster"]
    if not records:
        return _with_key(s, "intent", title, "ready", "enrich-intent", "anthropic", "no narratives yet")
    if _newer(s, s.clusters_path, s.intent_path):
        return _with_key(s, "intent", title, "stale", "enrich-intent", "anthropic",
                         "clusters changed since the narratives were written")
    failed = sum(1 for cid in s.intent_rejects if cid.startswith("intent-cluster-"))
    undecided = undecided_intent(records, s.decisions)
    if undecided:
        extra = f" · {failed} failed, re-run after reviewing" if failed else ""
        return Step("intent", title, "review",
                    summary=f"{len(undecided)} of {len(records)} to review{extra}", tab="intent")
    if failed:
        # enrich --intent drafts the global card only once every cluster has a record.
        return _with_key(s, "intent", title, "ready", "enrich-intent", "anthropic",
                         f"{_n(failed, 'narrative')} failed validation — re-run to retry")
    kept = [cid for cid in effective_narratives(records, s.decisions) if cid is not None]
    if not kept:
        return Step("intent", title, "review", summary="every narrative was rejected — edit at least one",
                    tab="intent")
    return Step("intent", title, "done", summary=f"{len(kept)} kept of {len(records)}", tab="intent")


def global_step(s: Snapshot, intent: Step) -> Step:
    title = "global card"
    if intent.state != "done":
        return _blocked("global", title, "reviewed intent narratives")
    records = [r for r in s.intent_records if r.kind == "cluster"]
    effective = effective_narratives(records, s.decisions)
    narratives = [effective[cid] for cid in sorted(k for k in effective if k is not None)]
    expected = intent_id(global_bundle(narratives))
    card = next((r for r in s.intent_records if r.kind == "global"), None)
    if card is None:
        summary = ("the last draft failed validation — re-run to retry"
                   if "intent-global" in s.intent_rejects else "not drafted yet")
        return _with_key(s, "global", title, "ready", "enrich-intent", "anthropic", summary)
    if card.intent_id != expected:
        return _with_key(s, "global", title, "stale", "enrich-intent", "anthropic",
                         "narratives changed since the card was drafted")
    verdict = s.decisions.get(card.intent_id)
    if verdict is None or verdict.mode != "intent":
        return Step("global", title, "review", summary="1 card to review", tab="intent")
    if verdict.verdict == "reject":
        # Re-running reuses a card whose narratives are unchanged: edit it instead.
        return Step("global", title, "review", summary="rejected — edit it in the intent tab instead",
                    tab="intent")
    return Step("global", title, "done", summary="reviewed", tab="intent")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add personalised_agents/pipeline/snapshot.py personalised_agents/pipeline/steps.py tests/pipeline_fakes.py tests/test_pipeline_steps.py
git commit -m "feat(pipeline): snapshot of data/ and the curate-data steps"
```

---

### Task 6: The prepare-evals steps

**Files:**
- Modify: `personalised_agents/pipeline/snapshot.py`, `personalised_agents/pipeline/steps.py`
- Test: `tests/test_pipeline_steps.py` (append)

**Interfaces:**
- Consumes: `evaluate.evalset` (`load_evalset`, `EvalsetError`, `Evalset`), `evaluate.batches.pending_meta`, `evaluate.store.load_state`, `evaluate.planning.plan_run` (Task 2), `evaluate.report` (`reconcile`, `pretraining_check`, `leaderboard`).
- Produces: `Snapshot` facts `evalset_or_error: tuple[Evalset | None, str | None]` (+ property `evalset`), `build_pending: bool`, `smoke: dict | None`, `run_plan` (`RunPlan | None` — None unless the eval set loads and its `holdout_fraction` matches), `outcomes`, `pretraining: tuple[bool, str] | None`, `leaderboard_line: str | None`; steps `evalset_step(s, global_card)`, `modal_step(s)`, `smoke_step(s)`, `baselines_step(s, evalset)`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pipeline_steps.py` (and add to its imports: `from dataclasses import replace`, `from types import SimpleNamespace`, `from personalised_agents.pipeline.steps import baselines_step, evalset_step, modal_step, smoke_step`, `from tests.eval_fakes import make_evalset`):

```python
# -- phase 2: prepare evals -------------------------------------------------------

GLOBAL_DONE = Step("global", "global card", "done")
EVALSET_DONE = Step("evalset", "eval set", "done")
EVALSET = make_evalset([(f"interest-0{i}", "interest", f"Q{i}?", []) for i in range(3)])


def fake_run(plan=None, battles=(), checks=(), pending=None):
    return SimpleNamespace(plan=plan or {}, battles=list(battles), checks=list(checks),
                           pending_judge=pending or {})


def battle(first, second):
    return SimpleNamespace(first=first, second=second)


def test_evalset_steps(tmp_path):
    config = make_config(tmp_path)
    nothing = dict(evalset_or_error=(None, None), build_pending=False)
    blocked = evalset_step(snap(config, tmp_path, **nothing), Step("global", "global card", "review"))
    assert blocked.blocked_by == ["a reviewed global card"]
    assert evalset_step(snap(config, tmp_path, **nothing), GLOBAL_DONE).actions == ["evaluate-build"]
    pending = evalset_step(snap(config, tmp_path, evalset_or_error=(None, None), build_pending=True),
                           Step("global", "global card", "review"))
    assert (pending.state, pending.actions) == ("ready", ["evaluate-build"])
    assert "waiting to be collected" in pending.summary
    eval_dir = Path(config.evaluate.eval_dir)
    eval_dir.mkdir(parents=True)
    (eval_dir / "draft.yaml").write_text("[]\n")
    (eval_dir / "draft.manifest.json").write_text("{}\n")
    review = evalset_step(snap(config, tmp_path, **nothing), GLOBAL_DONE)
    assert (review.state, review.actions) == ("review", ["evaluate-freeze"])
    assert "draft.yaml" in review.hint
    done = evalset_step(snap(config, tmp_path, evalset_or_error=(EVALSET, None)), GLOBAL_DONE)
    assert (done.state, done.summary) == ("done", "3 questions frozen")
    moved = evalset_step(snap(config, tmp_path,
                              evalset_or_error=(replace(EVALSET, holdout_fraction=0.25), None)), GLOBAL_DONE)
    assert (moved.state, moved.actions) == ("stale", ["evaluate-rebuild"])


def test_evalset_that_cannot_be_trusted_offers_a_refreeze(tmp_path):
    config = make_config(tmp_path)
    path = Path(config.evaluate.eval_dir) / "evalset.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    step = evalset_step(snap(config, tmp_path), GLOBAL_DONE)
    assert (step.state, step.actions) == ("stale", ["evaluate-refreeze"])
    assert "not valid JSON" in step.hint


def test_modal_and_smoke_steps(tmp_path):
    config = make_config(tmp_path)
    assert modal_step(snap(config, tmp_path, modal_ready=False)).actions == ["modal-connect"]
    assert modal_step(snap(config, tmp_path, modal_ready=True)).state == "done"
    assert smoke_step(snap(config, tmp_path, modal_ready=False)).blocked_by == ["Modal (connect it)"]
    first = smoke_step(snap(config, tmp_path, modal_ready=True, smoke=None))
    assert (first.actions, first.summary) == (["evaluate-smoke"], "not run yet")
    failed = smoke_step(snap(config, tmp_path, modal_ready=True, smoke={"passed": False}))
    assert failed.summary == "the last run failed"
    assert smoke_step(snap(config, tmp_path, modal_ready=True, smoke={"passed": True})).state == "done"


def test_baselines_steps(tmp_path):
    config = make_config(tmp_path)
    assert baselines_step(snap(config, tmp_path, modal_ready=True),
                          Step("evalset", "eval set", "review")).blocked_by == ["a frozen eval set"]
    assert baselines_step(snap(config, tmp_path, modal_ready=False), EVALSET_DONE).blocked_by == ["Modal (connect it)"]
    todo = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(
        plan={"base": [1, 2], "finetuned": [3]},
        battles=[battle("base", "cheatsheet"), battle("base", "finetuned")])), EVALSET_DONE)
    assert (todo.state, todo.actions, todo.summary) == ("ready", ["evaluate-run"], "2 answers and 1 judgement to go")
    waiting = baselines_step(snap(config, tmp_path, modal_ready=True,
                                  run_plan=fake_run(pending={"b-00000": {}})), EVALSET_DONE)
    assert waiting.state == "ready" and "waiting to be collected" in waiting.summary
    ok = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                             pretraining=(True, "OK: fine.")), EVALSET_DONE)
    assert (ok.state, ok.summary) == ("done", "pre-training check: OK")
    warn = baselines_step(snap(config, tmp_path, modal_ready=True, run_plan=fake_run(),
                               pretraining=(False, "WARNING: weak.")), EVALSET_DONE)
    assert (warn.state, warn.summary) == ("review", "pre-training check: WARNING")
    assert "report.md" in warn.hint
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: FAIL with `ImportError: cannot import name 'baselines_step'`.

- [ ] **Step 3: Write the implementation**

Add to the imports of `personalised_agents/pipeline/snapshot.py`:

```python
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.evaluate.evalset import Evalset, EvalsetError, load_evalset
from personalised_agents.evaluate.planning import RunPlan, plan_run
from personalised_agents.evaluate.report import leaderboard, pretraining_check, reconcile
from personalised_agents.evaluate.store import load_state
```

(merge `load_state` into the existing `evaluate.store` import), and append to the `Snapshot` class:

```python
    # -- phase 2 -------------------------------------------------------------

    @cached_property
    def evalset_or_error(self) -> tuple[Evalset | None, str | None]:
        try:
            return load_evalset(self.eval_paths.evalset), None
        except FileNotFoundError:
            return None, None
        except EvalsetError as error:
            return None, str(error)

    @property
    def evalset(self) -> Evalset | None:
        return self.evalset_or_error[0]

    @cached_property
    def build_pending(self) -> bool:
        return pending_meta(self.eval_paths.state, "build") is not None

    @cached_property
    def smoke(self) -> dict | None:
        return load_state(self.eval_paths.smoke) if self.eval_paths.smoke.exists() else None

    @cached_property
    def run_plan(self) -> RunPlan | None:
        evalset = self.evalset
        if evalset is None or evalset.holdout_fraction != self.config.synthesize.holdout_fraction:
            return None
        return plan_run(self.config, self.eval_paths, evalset, gpt_available=self.has_key("openai"))

    @cached_property
    def outcomes(self) -> list:
        run = self.run_plan
        if run is None:
            return []
        return reconcile(run.evalset, read_records(self.eval_paths.judgments), run.ctx.arms,
                         judge_model=self.config.evaluate.judge_model, excluded=run.ctx.excluded)

    @cached_property
    def pretraining(self) -> tuple[bool, str] | None:
        return pretraining_check(self.outcomes, seed=self.config.evaluate.seed)

    @cached_property
    def leaderboard_line(self) -> str | None:
        run = self.run_plan
        if run is None:
            return None
        outcomes = self.outcomes
        present = [arm.name for arm in run.ctx.arms if any(arm.name in (o.a, o.b) for o in outcomes)]
        if len(present) < 2:
            return None
        board = leaderboard(outcomes, present)
        return " · ".join(f"{name} {board[name]:.0f}" for name in sorted(present, key=lambda n: -board[n]))
```

Append to `personalised_agents/pipeline/steps.py`:

```python
# -- phase 2: prepare evals --------------------------------------------------------

BASELINE_ARMS = ("base", "cheatsheet", "gpt")


def evalset_step(s: Snapshot, global_card: Step) -> Step:
    title = "eval set"
    evalset, error = s.evalset_or_error
    if error:
        return Step("evalset", title, "stale", summary="evalset.json cannot be trusted", hint=error,
                    actions=["evaluate-refreeze"])
    if evalset is not None:
        if evalset.holdout_fraction != s.config.synthesize.holdout_fraction:
            return _with_key(s, "evalset", title, "stale", "evaluate-rebuild", "anthropic",
                             "synthesize.holdout_fraction changed since freezing")
        return Step("evalset", title, "done", summary=f"{_n(len(evalset.items), 'question')} frozen")
    if s.build_pending:
        return _with_key(s, "evalset", title, "ready", "evaluate-build", "anthropic",
                         "a drafting batch is waiting to be collected")
    paths = s.eval_paths
    if paths.draft.exists() and paths.manifest.exists():
        return Step("evalset", title, "review", summary="the draft is ready for your edits",
                    hint=f"Edit {paths.draft} (delete or reword questions), then freeze it.",
                    actions=["evaluate-freeze"])
    if global_card.state != "done":
        return _blocked("evalset", title, "a reviewed global card")
    return _with_key(s, "evalset", title, "ready", "evaluate-build", "anthropic", "not drafted yet")


def modal_step(s: Snapshot) -> Step:
    if s.modal_ready:
        return Step("modal", "modal", "done", summary="connected")
    return Step("modal", "modal", "ready", summary="not connected", actions=["modal-connect"])


def smoke_step(s: Snapshot) -> Step:
    title = "smoke test"
    if not s.modal_ready:
        return _blocked("smoke", title, "Modal (connect it)")
    smoke = s.smoke
    if smoke and smoke.get("passed"):
        return Step("smoke", title, "done", summary="passed")
    return Step("smoke", title, "ready", summary="the last run failed" if smoke else "not run yet",
                actions=["evaluate-smoke"])


def _to_go(missing: int, judgements: int) -> str:
    parts = []
    if missing:
        parts.append(_n(missing, "answer"))
    if judgements:
        parts.append(_n(judgements, "judgement"))
    return " and ".join(parts) + " to go" if parts else ""


def _waiting(summary: str, run) -> str:
    if not run.pending_judge:
        return summary
    note = "a judge batch is waiting to be collected"
    return f"{summary} · {note}" if summary else note


def baselines_step(s: Snapshot, evalset: Step) -> Step:
    title = "baselines"
    needs = []
    if evalset.state != "done":
        needs.append("a frozen eval set")
    if not s.modal_ready:
        needs.append("Modal (connect it)")
    if needs:
        return _blocked("baselines", title, *needs)
    run = s.run_plan
    names = {"base", "cheatsheet"} | ({"gpt"} if s.has_key("openai") else set())
    missing = sum(len(run.plan.get(name, [])) for name in names)
    judgements = (sum(1 for b in run.battles if b.first in names and b.second in names)
                  + sum(1 for c in run.checks if c[1] in names))
    if missing or judgements or run.pending_judge:
        return _with_key(s, "baselines", title, "ready", "evaluate-run", "anthropic",
                         _waiting(_to_go(missing, judgements), run))
    check = s.pretraining
    if check is None:
        return Step("baselines", title, "done", summary="judged")
    ok, message = check
    if ok:
        return Step("baselines", title, "done", summary="pre-training check: OK", hint=message)
    return Step("baselines", title, "review", summary="pre-training check: WARNING",
                hint=f"{message} See {s.eval_paths.report}.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/pipeline/snapshot.py personalised_agents/pipeline/steps.py tests/test_pipeline_steps.py
git commit -m "feat(pipeline): prepare-evals steps — eval set, Modal, smoke, baselines"
```

---

### Task 7: The train and compare steps

**Files:**
- Modify: `personalised_agents/pipeline/snapshot.py`, `personalised_agents/pipeline/steps.py`
- Test: `tests/test_pipeline_steps.py` (append)

**Interfaces:**
- Consumes: `export.cli.select_from_files` (Task 3), `train.runs` (`load_registry`, `Registry`, `RegistryError`, `Run`), `train.dataset` (`load_dataset`, `split_rows`, `estimate_cost`), `evaluate.arms.current_adapter`, `AdapterInfo`.
- Produces: `Snapshot` facts `candidates_count`, `selection`, `latest_examples_decision: float | None`, `dataset_sha`, `dataset_rows`, `registry_or_error: tuple[Registry | None, str | None]`, `adapter: AdapterInfo | None`, `train_estimate: float | None`; steps `synthesize_step(s, global_card)`, `examples_step(s, synthesize)`, `export_step(s, synthesize)`, `train_step(s, export)`, `adapter_smoke_step(s)`, `finetuned_step(s, evalset)`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pipeline_steps.py` (add to its imports: `import os`, `from personalised_agents.evaluate.arms import AdapterInfo`, `from personalised_agents.train.runs import Registry, Run`, `from personalised_agents.pipeline.steps import adapter_smoke_step, examples_step, export_step, finetuned_step, synthesize_step, train_step`):

```python
# -- phase 3: train -----------------------------------------------------------------

SYNTH_DONE = Step("synthesize", "synthesize", "done")
EXPORT_DONE = Step("export", "export", "done")


def test_synthesize_is_stale_only_when_older_than_intent(tmp_path):
    config = make_config(tmp_path)
    assert synthesize_step(snap(config, tmp_path), Step("global", "global card", "review")).state == "blocked"
    assert synthesize_step(snap(config, tmp_path), GLOBAL_DONE).actions == ["synthesize"]
    intent = Path(config.enrich.corpus_dir) / "intent.jsonl"
    write_lines(intent, 1)
    candidates = Path(config.synthesize.candidates_path)
    write_lines(candidates, 4)
    same = intent.stat().st_mtime
    os.utime(candidates, (same, same))
    assert synthesize_step(snap(config, tmp_path), GLOBAL_DONE).state == "done"
    touch_later(intent)
    stale = synthesize_step(snap(config, tmp_path), GLOBAL_DONE)
    assert (stale.state, stale.actions) == ("stale", ["synthesize"])
    assert stale.summary == "4 candidates, older than the intent narratives"


def test_examples_steps(tmp_path):
    config = make_config(tmp_path)
    assert examples_step(snap(config, tmp_path), Step("synthesize", "synthesize", "stale")).state == "blocked"
    review = examples_step(snap(config, tmp_path, selection=SimpleNamespace(counts={"needs_review": 3})), SYNTH_DONE)
    assert (review.state, review.tab, review.summary) == ("review", "examples", "3 flagged to review")
    assert examples_step(snap(config, tmp_path, selection=SimpleNamespace(counts={"needs_review": 0})),
                         SYNTH_DONE).state == "done"


def test_export_steps(tmp_path):
    config = make_config(tmp_path)
    assert export_step(snap(config, tmp_path), Step("synthesize", "synthesize", "blocked")).state == "blocked"
    assert export_step(snap(config, tmp_path), SYNTH_DONE).actions == ["export"]
    write_lines(Path(config.synthesize.candidates_path), 3)
    dataset = Path(config.synthesize.dataset_path)
    write_lines(dataset, 2)
    touch_later(dataset)
    done = export_step(snap(config, tmp_path, latest_examples_decision=None), SYNTH_DONE)
    assert (done.state, done.summary) == ("done", "2 examples")
    later = dataset.stat().st_mtime + 100
    stale = export_step(snap(config, tmp_path, latest_examples_decision=later), SYNTH_DONE)
    assert (stale.state, stale.actions) == ("stale", ["export"])


def run_record(run_id="run-1", *, phase="done", verified=True, sha="a" * 64):
    return Run(run_id=run_id, identity="i", created_at="2026-10-20T00:00:00Z",
               base_model="Qwen/Qwen3.5-4B", hyperparams={}, dataset={"sha256": sha},
               estimate={}, phase=phase, adapter_verified=verified)


def test_train_steps(tmp_path):
    config = make_config(tmp_path)
    empty = (Registry(), None)
    assert train_step(snap(config, tmp_path, keys=("together",), registry_or_error=empty),
                      Step("export", "export", "ready")).state == "blocked"
    ready = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=empty), EXPORT_DONE)
    assert (ready.state, ready.actions) == ("ready", ["train"])
    no_key = train_step(snap(config, tmp_path, keys=(), registry_or_error=empty), EXPORT_DONE)
    assert "TOGETHER_API_KEY" in no_key.blocked_by[0]
    flying = (Registry(runs=[run_record(phase="training")]), None)
    resume = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=flying),
                        Step("export", "export", "blocked"))
    assert resume.state == "ready" and "resume" in resume.summary
    trained = (Registry(current="run-1", runs=[run_record()]), None)
    done = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=trained,
                           dataset_sha="a" * 64), EXPORT_DONE)
    assert (done.state, done.summary) == ("done", "adapter from run run-1")
    stale = train_step(snap(config, tmp_path, keys=("together",), registry_or_error=trained,
                            dataset_sha="b" * 64), EXPORT_DONE)
    assert (stale.state, stale.actions) == ("stale", ["train"])


def test_unreadable_models_json_blocks_train_with_the_reason(tmp_path):
    config = make_config(tmp_path)
    models = Path(config.train.models_path)
    models.parent.mkdir(parents=True, exist_ok=True)
    models.write_text("{not json")
    step = train_step(snap(config, tmp_path, keys=("together",)), EXPORT_DONE)
    assert step.state == "blocked" and "unreadable" in step.blocked_by[0]


# -- phase 4: compare ---------------------------------------------------------------

def test_adapter_smoke_steps(tmp_path):
    config = make_config(tmp_path)
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    assert adapter_smoke_step(snap(config, tmp_path, adapter=None)).blocked_by == ["a trained adapter (train)"]
    assert adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=False)).blocked_by == ["Modal (connect it)"]
    base_only = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                        smoke={"passed": True, "adapter_sha256": None}))
    assert (base_only.actions, base_only.summary) == (["evaluate-smoke"], "not run with this adapter yet")
    failed = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                     smoke={"passed": False, "adapter_sha256": "c" * 64}))
    assert failed.summary == "the last run with this adapter failed"
    done = adapter_smoke_step(snap(config, tmp_path, adapter=adapter, modal_ready=True,
                                   smoke={"passed": True, "adapter_sha256": "c" * 64}))
    assert done.state == "done"


def test_finetuned_steps(tmp_path):
    config = make_config(tmp_path)
    adapter = AdapterInfo("run-1", tmp_path, "c" * 64)
    needs = finetuned_step(snap(config, tmp_path, adapter=None, modal_ready=False),
                           Step("evalset", "eval set", "blocked")).blocked_by
    assert needs == ["a trained adapter (train)", "a frozen eval set", "Modal (connect it)"]
    todo = finetuned_step(snap(config, tmp_path, adapter=adapter, modal_ready=True, run_plan=fake_run(
        plan={"finetuned": [1]},
        battles=[battle("base", "finetuned"), battle("finetuned", "gpt"), battle("base", "cheatsheet")])),
        EVALSET_DONE)
    assert (todo.state, todo.actions, todo.summary) == ("ready", ["evaluate-run"], "1 answer and 2 judgements to go")
    done = finetuned_step(snap(config, tmp_path, adapter=adapter, modal_ready=True, run_plan=fake_run(),
                               leaderboard_line="finetuned 1043 · base 1000"), EVALSET_DONE)
    assert (done.state, done.summary) == ("done", "finetuned 1043 · base 1000")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: FAIL with `ImportError: cannot import name 'adapter_smoke_step'`.

- [ ] **Step 3: Write the implementation**

Add to the imports of `personalised_agents/pipeline/snapshot.py`:

```python
import hashlib
from datetime import datetime

from personalised_agents.evaluate.arms import AdapterInfo, current_adapter
from personalised_agents.export.cli import select_from_files
from personalised_agents.export.exporter import ExportResult
from personalised_agents.train.dataset import estimate_cost, load_dataset, split_rows
from personalised_agents.train.runs import Registry, RegistryError, load_registry
```

and append to the `Snapshot` class:

```python
    # -- phase 3 -------------------------------------------------------------

    @cached_property
    def candidates_count(self) -> int | None:
        return self.count_lines(self.candidates_path)

    @cached_property
    def selection(self) -> ExportResult | None:
        return select_from_files(self.candidates_path, self.corpus_dir, self.decisions_path,
                                 holdout_fraction=self.config.synthesize.holdout_fraction)

    @cached_property
    def latest_examples_decision(self) -> float | None:
        stamps = [datetime.fromisoformat(d.ts).timestamp()
                  for d in self.decisions.values() if d.mode == "examples"]
        return max(stamps) if stamps else None

    @cached_property
    def dataset_sha(self) -> str | None:
        if not self.dataset_path.exists():
            return None
        return hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()

    @cached_property
    def dataset_rows(self) -> int | None:
        return self.count_lines(self.dataset_path)

    @cached_property
    def registry_or_error(self) -> tuple[Registry | None, str | None]:
        try:
            return load_registry(self.config.train.models_path), None
        except RegistryError as error:
            return None, str(error)

    @cached_property
    def train_estimate(self) -> float | None:
        if not self.dataset_path.exists():
            return None
        dataset, problems = load_dataset(self.dataset_path)
        if problems:
            return None
        t = self.config.train
        train_rows, validation_rows = split_rows(dataset.rows, t.validation_fraction)
        return estimate_cost(
            train_rows, validation_rows, epochs=t.epochs, n_evals=t.n_evals,
            price_per_million_tokens=t.price_per_million_tokens, min_charge_usd=t.min_charge_usd,
        ).usd

    # -- phase 4 -------------------------------------------------------------

    @cached_property
    def adapter(self) -> AdapterInfo | None:
        return current_adapter(self.config.train.models_path)[0]
```

Append to `personalised_agents/pipeline/steps.py`:

```python
# -- phase 3: train ------------------------------------------------------------------

def synthesize_step(s: Snapshot, global_card: Step) -> Step:
    title = "synthesize"
    if global_card.state != "done":
        return _blocked("synthesize", title, "a reviewed global card")
    count = s.candidates_count
    if count is None:
        return _with_key(s, "synthesize", title, "ready", "synthesize", "anthropic", "no candidates yet")
    if _newer(s, s.intent_path, s.candidates_path):
        return _with_key(s, "synthesize", title, "stale", "synthesize", "anthropic",
                         f"{_n(count, 'candidate')}, older than the intent narratives")
    return Step("synthesize", title, "done", summary=_n(count, "candidate"))


def examples_step(s: Snapshot, synthesize: Step) -> Step:
    if synthesize.state != "done":
        return _blocked("examples", "examples", "fresh candidates (synthesize)")
    flagged = s.selection.counts["needs_review"]
    if flagged:
        return Step("examples", "examples", "review", summary=f"{flagged:,} flagged to review", tab="examples")
    return Step("examples", "examples", "done", summary="nothing flagged left", tab="examples")


def export_step(s: Snapshot, synthesize: Step) -> Step:
    if synthesize.state != "done":
        return _blocked("export", "export", "fresh candidates (synthesize)")
    rows = s.dataset_rows
    if rows is None:
        return Step("export", "export", "ready", summary="not exported yet", actions=["export"])
    inputs = [t for t in (s.mtime(s.candidates_path), s.latest_examples_decision) if t is not None]
    if inputs and (s.mtime(s.dataset_path) or 0) < max(inputs):
        return Step("export", "export", "stale", summary="candidates or reviews changed since the export",
                    actions=["export"])
    return Step("export", "export", "done", summary=_n(rows, "example"))


def train_step(s: Snapshot, export: Step) -> Step:
    title = "train"
    registry, error = s.registry_or_error
    if error:
        return _blocked("train", title, f"a readable models.json ({error})")
    running = registry.in_flight()
    if running is not None:
        return _with_key(s, "train", title, "ready", "train", "together",
                         f"run {running.run_id} is {running.phase} on Together — run to resume")
    if export.state != "done":
        return _blocked("train", title, "an up-to-date training set (export)")
    current = next((r for r in registry.runs if r.run_id == registry.current), None)
    if current is not None and current.adapter_verified:
        if current.dataset.get("sha256") == s.dataset_sha:
            return Step("train", title, "done", summary=f"adapter from run {current.run_id}")
        return _with_key(s, "train", title, "stale", "train", "together",
                         f"the training set changed since run {current.run_id}")
    return _with_key(s, "train", title, "ready", "train", "together", "not trained yet")


# -- phase 4: compare ----------------------------------------------------------------

def adapter_smoke_step(s: Snapshot) -> Step:
    title = "adapter smoke"
    adapter = s.adapter
    if adapter is None:
        return _blocked("adapter_smoke", title, "a trained adapter (train)")
    if not s.modal_ready:
        return _blocked("adapter_smoke", title, "Modal (connect it)")
    smoke = s.smoke or {}
    this_adapter = smoke.get("adapter_sha256") == adapter.sha256
    if this_adapter and smoke.get("passed"):
        return Step("adapter_smoke", title, "done", summary="passed with the adapter")
    summary = "the last run with this adapter failed" if this_adapter else "not run with this adapter yet"
    return Step("adapter_smoke", title, "ready", summary=summary, actions=["evaluate-smoke"])


def finetuned_step(s: Snapshot, evalset: Step) -> Step:
    title = "fine-tuned eval"
    needs = []
    if s.adapter is None:
        needs.append("a trained adapter (train)")
    if evalset.state != "done":
        needs.append("a frozen eval set")
    if not s.modal_ready:
        needs.append("Modal (connect it)")
    if needs:
        return _blocked("finetuned", title, *needs)
    run = s.run_plan
    missing = len(run.plan.get("finetuned", []))
    judgements = (sum(1 for b in run.battles if "finetuned" in (b.first, b.second))
                  + sum(1 for c in run.checks if c[1] == "finetuned"))
    if missing or judgements or run.pending_judge:
        return _with_key(s, "finetuned", title, "ready", "evaluate-run", "anthropic",
                         _waiting(_to_go(missing, judgements), run))
    return Step("finetuned", title, "done", summary=s.leaderboard_line or "judged")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline_steps.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/pipeline/snapshot.py personalised_agents/pipeline/steps.py tests/test_pipeline_steps.py
git commit -m "feat(pipeline): train and compare steps"
```

---

### Task 8: `status` — phases, Next, JSON and text

**Files:**
- Create: `personalised_agents/pipeline/status.py`, `personalised_agents/pipeline/cli.py`
- Modify: `personalised_agents/cli.py` (register `status`)
- Test: `tests/test_pipeline_status.py`

**Interfaces:**
- Consumes: every step function (Tasks 5–7), `ACTIONS`, `KEY_ENV` (Task 4), `Snapshot`, `evaluate.costs.estimate_drafting`, `evaluate.sources.FAMILIES`.
- Produces: `PHASES`, `GLYPHS`; `build_steps(s) -> list[tuple[str, str, list[Step]]]`; `phase_view(phase_id, title, steps) -> dict`; `find_next(phases, actions) -> dict`; `build_status(config, *, environ=None, home=None, now=None) -> dict` (the spec §3 shape: `version`, `generated_at`, `next`, `phases`, `actions`, `keys`); `render_text(status) -> str`; the `status [--config] [--json]` subcommand.

- [ ] **Step 1: Write the failing tests**

`tests/test_pipeline_status.py`:

```python
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision, domain_item_id
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.fetch import write_page
from personalised_agents.enrich.intent import write_intent
from personalised_agents.pipeline.status import build_status, find_next, phase_view, render_text
from personalised_agents.pipeline.steps import Step
from tests.eval_fakes import page
from tests.pipeline_fakes import cluster_record, make_config, write_domains, write_lines

NOW = datetime(2026, 10, 24, 18, 0, tzinfo=timezone.utc)


def test_phase_view_leads_with_the_first_unfinished_or_stale_step():
    steps = [Step("extract", "extract", "done"),
             Step("intent", "intent", "review", summary="2 of 2 to review", tab="intent")]
    assert phase_view("curate", "Curate data", steps)["summary"] == "intent: 2 of 2 to review"
    assert phase_view("curate", "Curate data", steps)["state"] == "review"
    blocked = [Step("evalset", "eval set", "blocked", blocked_by=["a reviewed global card"])]
    assert phase_view("evals", "Prepare evals", blocked)["summary"] == "eval set: needs a reviewed global card"
    done = phase_view("train", "Train", [Step("a", "a", "done"), Step("b", "b", "done")])
    assert (done["state"], done["summary"]) == ("done", "2 steps done")
    stale = phase_view("train", "Train", [Step("a", "a", "ready", summary="x"), Step("b", "b", "stale", summary="y")])
    assert (stale["state"], stale["summary"]) == ("stale", "b: y")


def test_next_is_the_first_review_ready_or_stale_step():
    review = [("curate", "Curate data", [Step("extract", "extract", "done"),
                                         Step("intent", "intent", "review", summary="2 to review", tab="intent")])]
    nxt = find_next(review, {})
    assert (nxt["kind"], nxt["step"], nxt["tab"], nxt["title"]) == ("review", "intent", "intent", "Review your intent narratives")
    assert "cheat sheet" in nxt["why"]
    ready = [("curate", "Curate data", [Step("intent", "intent", "ready", actions=["enrich-intent"])])]
    nxt = find_next(ready, {"enrich-intent": {"label": "Write intent narratives"}})
    assert (nxt["kind"], nxt["action"], nxt["title"]) == ("run", "enrich-intent", "Write intent narratives")
    blocked = [("evals", "Prepare evals", [Step("evalset", "eval set", "blocked", blocked_by=["a reviewed global card"])])]
    assert find_next(blocked, {})["why"] == "needs a reviewed global card"
    assert find_next([("train", "Train", [Step("a", "a", "done")])], {})["kind"] == "done"


def test_status_on_an_empty_tree_points_at_extract(tmp_path):
    status = build_status(make_config(tmp_path), environ={}, home=tmp_path, now=NOW)
    assert (status["version"], status["generated_at"]) == (1, "2026-10-24T18:00:00Z")
    assert (status["next"]["kind"], status["next"]["action"]) == ("run", "extract")
    assert [p["id"] for p in status["phases"]] == ["curate", "evals", "train", "compare"]
    assert status["actions"]["extract"]["command"] == "uv run personalised-agents extract"
    assert status["keys"] == {"anthropic": False, "together": False, "openai": False, "modal": False}


def test_status_json_never_contains_a_key_value(tmp_path):
    environ = {"ANTHROPIC_API_KEY": "sk-ant-SECRET-1", "TOGETHER_API_KEY": "tg-SECRET-2",
               "OPENAI_API_KEY": "sk-SECRET-3"}
    status = build_status(make_config(tmp_path), environ=environ, home=tmp_path)
    assert "SECRET" not in json.dumps(status)
    assert status["keys"]["anthropic"] is True


def test_status_makes_no_network_call(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("status must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    build_status(make_config(tmp_path), environ={"ANTHROPIC_API_KEY": "k"}, home=tmp_path)


def test_status_follows_a_real_curate_tree(tmp_path):
    config = make_config(tmp_path)
    write_lines(Path(config.extract.output_path), 5)
    write_domains(config, ["docs.example.com"])
    append_decision(config.enrich.decisions_path, Decision(
        item_id=domain_item_id("docs.example.com"), mode="domains", verdict="keep",
        ts="2026-10-24T00:00:00+00:00"))
    corpus = Path(config.enrich.corpus_dir)
    summarised = page("https://docs.example.com/a", summary="S")
    write_page(summarised, corpus / "pages")
    write_clusters([Cluster(0, "A", (summarised.page_id,), ("docs.example.com",), 1)], corpus / "clusters.json")
    write_intent([cluster_record(0)], corpus / "intent.jsonl")
    status = build_status(config, environ={"ANTHROPIC_API_KEY": "k"}, home=tmp_path)
    assert (status["next"]["step"], status["next"]["kind"]) == ("intent", "review")
    curate = status["phases"][0]
    assert curate["state"] == "review"
    assert [s["state"] for s in curate["steps"]] == ["done", "done", "done", "review", "blocked"]
    assert status["phases"][1]["state"] == "blocked"
    assert set(status["actions"]) == {"modal-connect"}


def test_render_text_lists_next_phases_and_keys(tmp_path):
    text = render_text(build_status(make_config(tmp_path), environ={}, home=tmp_path))
    assert text.startswith("Next: Read your browser history")
    assert "uv run personalised-agents extract" in text
    assert "1 Curate data" in text and "4 Compare" in text
    assert "Keys: anthropic – · together – · openai – · modal –" in text


def test_status_cli_prints_json(tmp_path, capsys):
    make_config(tmp_path)
    assert main(["status", "--config", str(tmp_path / "config.yaml"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == 1
    assert main(["status", "--config", str(tmp_path / "config.yaml")]) == 0
    assert capsys.readouterr().out.startswith("Next:")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_pipeline_status.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'personalised_agents.pipeline.status'`.

- [ ] **Step 3: Write the implementation**

`personalised_agents/pipeline/status.py`:

```python
"""The pipeline at a glance: the four phases and their steps, the one thing
to do next, the commands on offer, and which keys are set. Built from a
Snapshot; never runs anything, never reaches a network."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from personalised_agents.config import Config
from personalised_agents.evaluate.costs import estimate_drafting
from personalised_agents.evaluate.sources import FAMILIES
from personalised_agents.pipeline.actions import ACTIONS, KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot
from personalised_agents.pipeline.steps import (
    ACTIONABLE,
    Step,
    adapter_smoke_step,
    baselines_step,
    corpus_step,
    domains_step,
    evalset_step,
    examples_step,
    export_step,
    extract_step,
    finetuned_step,
    global_step,
    intent_step,
    modal_step,
    smoke_step,
    synthesize_step,
    train_step,
)

PHASES = (("curate", "Curate data"), ("evals", "Prepare evals"), ("train", "Train"), ("compare", "Compare"))
GLYPHS = {"done": "✓", "review": "●", "ready": "▶", "blocked": "·", "stale": "!", "running": "…"}
REVIEW_TITLES = {
    "domains": "Review your domains",
    "intent": "Review your intent narratives",
    "global": "Review the global card",
    "evalset": "Edit the eval draft, then freeze it",
    "baselines": "Read the pre-training check",
    "examples": "Review flagged examples",
}
WHY = {
    "extract": "Everything starts from your browser history; nothing leaves the machine.",
    "domains": "Only domains you keep are ever fetched or sent anywhere.",
    "corpus": "Kept pages are fetched, summarised and grouped into interests.",
    "intent": "They feed the cheat sheet and the training data.",
    "global": "The eval questions and the cheat sheet build on this card.",
    "evalset": "The benchmark is frozen before any fine-tuned answer exists.",
    "modal": "The open-weight arms run on a rented GPU there.",
    "smoke": "Two cheap answers prove the Modal setup before a full run.",
    "baselines": "The pre-training check says whether the benchmark can detect personalisation, before you pay for training.",
    "synthesize": "Training examples are written from your corpus and narratives.",
    "examples": "Flagged examples stay out of training until you decide.",
    "export": "The reviewed examples become the training set.",
    "train": "Together trains the LoRA adapter.",
    "adapter_smoke": "Proves vLLM really applies your adapter.",
    "finetuned": "The fine-tuned arm joins the arena; the report gives the verdict.",
}


def build_steps(s: Snapshot) -> list[tuple[str, str, list[Step]]]:
    extract = extract_step(s)
    domains = domains_step(s)
    corpus = corpus_step(s)
    intent = intent_step(s)
    global_card = global_step(s, intent)
    evalset = evalset_step(s, global_card)
    synthesize = synthesize_step(s, global_card)
    export = export_step(s, synthesize)
    steps = {
        "curate": [extract, domains, corpus, intent, global_card],
        "evals": [evalset, modal_step(s), smoke_step(s), baselines_step(s, evalset)],
        "train": [synthesize, examples_step(s, synthesize), export, train_step(s, export)],
        "compare": [adapter_smoke_step(s), finetuned_step(s, evalset)],
    }
    return [(phase_id, title, steps[phase_id]) for phase_id, title in PHASES]


def _describe(step: Step) -> str:
    if step.state == "blocked":
        return f"{step.title}: needs {', '.join(step.blocked_by)}"
    return f"{step.title}: {step.summary}" if step.summary else step.title


def phase_view(phase_id: str, title: str, steps: list[Step]) -> dict:
    pending = [step for step in steps if step.state != "done"]
    if not pending:
        state, summary = "done", f"{len(steps)} steps done"
    else:
        lead = next((step for step in pending if step.state == "stale"), pending[0])
        state, summary = lead.state, _describe(lead)
    return {"id": phase_id, "title": title, "state": state, "summary": summary,
            "steps": [step.to_dict() for step in steps]}


def find_next(phases: list[tuple[str, str, list[Step]]], actions: Mapping[str, dict]) -> dict:
    for phase_id, _, steps in phases:
        for step in steps:
            if step.state not in ACTIONABLE:
                continue
            action = step.actions[0] if step.actions else None
            if step.state == "review":
                kind, title = "review", REVIEW_TITLES.get(step.id, f"Review {step.title}")
            else:
                kind = "run"
                title = actions[action]["label"] if action in actions else step.title
            return {"phase": phase_id, "step": step.id, "kind": kind, "title": title,
                    "summary": step.summary, "why": WHY.get(step.id, ""), "action": action,
                    "tab": step.tab, "hint": step.hint}
    for phase_id, _, steps in phases:
        for step in steps:
            if step.state == "blocked":
                return {"phase": phase_id, "step": step.id, "kind": "blocked",
                        "title": f"{step.title} is blocked", "summary": "",
                        "why": f"needs {', '.join(step.blocked_by)}", "action": None, "tab": None,
                        "hint": None}
    return {"phase": None, "step": None, "kind": "done", "title": "Everything is done",
            "summary": "", "why": "Read data/eval/report.md for the verdict.", "action": None,
            "tab": None, "hint": None}


def _cost(s: Snapshot, action_id: str) -> str | None:
    e = s.config.evaluate
    if action_id in ("evaluate-build", "evaluate-rebuild"):
        return f"~${estimate_drafting(len(FAMILIES) * e.draft_per_family, e):.2f}"
    if action_id == "evaluate-run" and s.run_plan is not None:
        return f"~${s.run_plan.estimate.total:.2f}"
    if action_id == "train" and s.train_estimate is not None:
        return f"~${s.train_estimate:.2f}"
    return None


def offered_actions(s: Snapshot, phases: list[tuple[str, str, list[Step]]]) -> dict[str, dict]:
    offered: dict[str, dict] = {}
    for _, _, steps in phases:
        for step in steps:
            if step.state not in ACTIONABLE:
                continue
            for action_id in step.actions:
                if action_id not in offered:
                    offered[action_id] = ACTIONS[action_id].to_dict(cost=_cost(s, action_id))
    return offered


def build_status(
    config: Config,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    now: datetime | None = None,
) -> dict:
    s = Snapshot(config, environ=environ, home=home)
    phases = build_steps(s)
    actions = offered_actions(s, phases)
    return {
        "version": 1,
        "generated_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "next": find_next(phases, actions),
        "phases": [phase_view(phase_id, title, steps) for phase_id, title, steps in phases],
        "actions": actions,
        "keys": {**{name: s.has_key(name) for name in KEY_ENV}, "modal": s.modal_ready},
    }


def render_text(status: dict) -> str:
    nxt = status["next"]
    lines = [f"Next: {nxt['title']}"]
    for field in ("summary", "why", "hint"):
        if nxt.get(field):
            lines.append(f"      {nxt[field]}")
    if nxt.get("tab"):
        lines.append(f"      → the {nxt['tab']} tab in `uv run personalised-agents curate`")
    action = status["actions"].get(nxt.get("action") or "")
    if action:
        lines.append(f"      → {action['command']}  ({action['cost']}; sends: {action['sends']})")
    lines.append("")
    for index, phase in enumerate(status["phases"], 1):
        lines.append(f"{index} {phase['title']:<15} {phase['state']:<8} {phase['summary']}")
        for step in phase["steps"]:
            detail = (f"needs {', '.join(step['blocked_by'])}" if step["state"] == "blocked"
                      else step["summary"])
            lines.append(f"    {GLYPHS.get(step['state'], '?')} {step['title']:<16} {detail}")
    lines.append("")
    keys = status["keys"]
    lines.append("Keys: " + " · ".join(
        f"{name} {'✓' if keys[name] else '–'}" for name in ("anthropic", "together", "openai", "modal")))
    return "\n".join(lines)
```

`personalised_agents/pipeline/cli.py`:

```python
"""`personalised-agents status`: where the pipeline stands and what to do
next. `--json` is what the curate app's pipeline tab reads."""

from __future__ import annotations

import argparse
import json

from personalised_agents.config import load_config
from personalised_agents.pipeline.status import build_status, render_text


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("status", help="Show where the pipeline stands and what to do next")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--json", action="store_true", help="machine-readable output (the curate app reads it)")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    status = build_status(load_config(args.config))
    print(json.dumps(status, ensure_ascii=False) if args.json else render_text(status))
    return 0
```

In `personalised_agents/cli.py`, add `from personalised_agents.pipeline import cli as pipeline_cli` to the imports and `pipeline_cli.add_parser(subparsers)` after `evaluate_cli.add_parser(subparsers)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pipeline_status.py tests/test_pipeline_steps.py tests/test_pipeline_actions.py -q && uv run pytest -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add personalised_agents/pipeline/status.py personalised_agents/pipeline/cli.py personalised_agents/cli.py tests/test_pipeline_status.py
git commit -m "feat(pipeline): status — phases, Next, actions and keys as JSON and text"
```

---

### Task 9: Server — `GET /api/pipeline`, `GET /api/keys`; `curate` passes the interpreter

**Files:**
- Create: `web/server/pipeline.ts`, `web/server/keys.ts`, `web/test/pipeline-api.test.ts`
- Modify: `web/server/app.ts`, `web/server/index.ts`, `personalised_agents/curate/cli.py`, `tests/test_curate_cli.py`

**Interfaces:**
- Consumes: `personalised-agents status --json` (Task 8).
- Produces:
  - `pipeline.ts`: `Runner` type `(cmd, args, { cwd, env }) => Promise<{ code: number | null; stdout: string; stderr: string }>`; `runCommand: Runner`; `makeStatusProvider({ python, repoRoot, env?, run? }) => () => Promise<unknown>`.
  - `keys.ts`: `KEY_ENV`, `KeyName`, `keyPresence(env) => Record<KeyName, "env" | null>`.
  - `makeApp` options gain `pipeline?: () => Promise<unknown>` and `env?: NodeJS.ProcessEnv`; routes `GET /api/pipeline` (200 JSON, 500 `{error}`, 503 without a provider) and `GET /api/keys`.
  - `curate` passes `PA_PYTHON` (`sys.executable`) and `PA_REPO_ROOT` (`Path.cwd()`) to the server.

- [ ] **Step 1: Write the failing tests**

`web/test/pipeline-api.test.ts`:

```ts
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { makeApp } from "../server/app";
import { makeStatusProvider, runCommand } from "../server/pipeline";

const TOKEN = "sekret";
let dataDir: string;

const req = (path: string, headers: Record<string, string> = {}) =>
  new Request(`http://127.0.0.1${path}`, {
    headers: { Host: "127.0.0.1", "X-Curate-Token": TOKEN, ...headers },
  });

beforeEach(() => {
  dataDir = mkdtempSync(join(tmpdir(), "curate-pipeline-"));
});

describe("GET /api/pipeline", () => {
  test("returns the status provider's JSON", async () => {
    const app = makeApp({ dataDir, token: TOKEN, pipeline: async () => ({ version: 1, next: { kind: "done" } }) });
    const res = await app.request(req("/api/pipeline"));
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ version: 1, next: { kind: "done" } });
  });

  test("a failing status is a 500 with its message", async () => {
    const app = makeApp({
      dataDir, token: TOKEN,
      pipeline: async () => { throw new Error("status failed (exit 1): boom"); },
    });
    const res = await app.request(req("/api/pipeline"));
    expect(res.status).toBe(500);
    expect((await res.json()).error).toContain("boom");
  });

  test("without a status provider it is 503", async () => {
    const res = await makeApp({ dataDir, token: TOKEN }).request(req("/api/pipeline"));
    expect(res.status).toBe(503);
  });

  test("pipeline and keys routes need the token and an allowed host", async () => {
    const app = makeApp({ dataDir, token: TOKEN, pipeline: async () => ({}) });
    for (const path of ["/api/pipeline", "/api/keys"]) {
      const noToken = new Request(`http://127.0.0.1${path}`, { headers: { Host: "127.0.0.1" } });
      expect((await app.request(noToken)).status).toBe(401);
      expect((await app.request(req(path, { Host: "evil.example.com" }))).status).toBe(403);
    }
  });
});

describe("GET /api/keys", () => {
  test("keys report presence only", async () => {
    const app = makeApp({
      dataDir, token: TOKEN,
      env: { ANTHROPIC_API_KEY: "sk-ant-SECRET", OPENAI_API_KEY: "   " },
    });
    const text = await (await app.request(req("/api/keys"))).text();
    expect(JSON.parse(text)).toEqual({ anthropic: "env", together: null, openai: null });
    expect(text).not.toContain("SECRET");
  });
});

describe("status provider", () => {
  test("runs python -m personalised_agents.cli status --json in the repo root", async () => {
    const calls: unknown[] = [];
    const provider = makeStatusProvider({
      python: "/venv/bin/python", repoRoot: "/repo", env: { A: "1" },
      run: async (cmd, args, options) => {
        calls.push({ cmd, args, options });
        return { code: 0, stdout: '{"version":1}', stderr: "" };
      },
    });
    expect(await provider()).toEqual({ version: 1 });
    expect(calls).toEqual([{
      cmd: "/venv/bin/python",
      args: ["-m", "personalised_agents.cli", "status", "--json"],
      options: { cwd: "/repo", env: { A: "1" } },
    }]);
  });

  test("a non-zero exit rejects with the end of stderr", async () => {
    const provider = makeStatusProvider({
      python: "py", repoRoot: "/repo",
      run: async () => ({ code: 1, stdout: "", stderr: "Traceback\n...\nKeyError: 'x'\n" }),
    });
    await expect(provider()).rejects.toThrow(/exit 1.*KeyError: 'x'/);
  });

  test("runCommand captures a real process's output and exit code", async () => {
    const result = await runCommand(
      process.execPath,
      ["-e", "process.stdout.write('ok'); process.stderr.write('warn'); process.exit(3)"],
      { cwd: tmpdir(), env: process.env },
    );
    expect(result).toEqual({ code: 3, stdout: "ok", stderr: "warn" });
  });
});
```

In `tests/test_curate_cli.py`, add `import sys` and `from pathlib import Path` at the top, and after `assert spawned["env"]["CURATE_TOKEN"]` in `test_run_spawns_server_and_opens_browser`:

```python
    assert spawned["env"]["PA_PYTHON"] == sys.executable
    assert spawned["env"]["PA_REPO_ROOT"] == str(Path.cwd())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test -- pipeline-api; cd .. && uv run pytest tests/test_curate_cli.py -q`
Expected: vitest FAIL (`Failed to resolve import "../server/pipeline"`); pytest FAIL with `KeyError: 'PA_PYTHON'`.

- [ ] **Step 3: Write the implementation**

`web/server/pipeline.ts`:

```ts
// Pipeline state comes from Python (`personalised-agents status --json`);
// the server never derives it from data/ itself. The runner is injectable
// so tests never start Python.
import { spawn } from "node:child_process";

export type Runner = (
  cmd: string,
  args: string[],
  options: { cwd: string; env: NodeJS.ProcessEnv },
) => Promise<{ code: number | null; stdout: string; stderr: string }>;

export const runCommand: Runner = (cmd, args, options) =>
  new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { cwd: options.cwd, env: options.env, stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });

export interface StatusOptions {
  python: string;
  repoRoot: string;
  env?: NodeJS.ProcessEnv;
  run?: Runner;
}

export function makeStatusProvider(options: StatusOptions): () => Promise<unknown> {
  const run = options.run ?? runCommand;
  return async () => {
    const result = await run(
      options.python,
      ["-m", "personalised_agents.cli", "status", "--json"],
      { cwd: options.repoRoot, env: options.env ?? process.env },
    );
    if (result.code !== 0) {
      const tail = result.stderr.trim().split("\n").slice(-2).join(" ");
      throw new Error(`status failed (exit ${result.code}): ${tail}`);
    }
    return JSON.parse(result.stdout);
  };
}
```

`web/server/keys.ts`:

```ts
// Which API keys are set — never their values.
export const KEY_ENV = {
  anthropic: "ANTHROPIC_API_KEY",
  together: "TOGETHER_API_KEY",
  openai: "OPENAI_API_KEY",
} as const;

export type KeyName = keyof typeof KEY_ENV;

export function keyPresence(env: NodeJS.ProcessEnv): Record<KeyName, "env" | null> {
  const presence = {} as Record<KeyName, "env" | null>;
  for (const [name, variable] of Object.entries(KEY_ENV) as [KeyName, string][]) {
    presence[name] = (env[variable] ?? "").trim() ? "env" : null;
  }
  return presence;
}
```

In `web/server/app.ts`, add `import { keyPresence } from "./keys";`, change the signature and add the routes after `/api/health`:

```ts
export function makeApp(options: {
  dataDir: string;
  token: string;
  distDir?: string;
  pipeline?: () => Promise<unknown>;
  env?: NodeJS.ProcessEnv;
}): Hono {
  const { dataDir, token, distDir, pipeline, env } = options;
```

```ts
  app.get("/api/pipeline", async (c) => {
    if (!pipeline) return c.json({ error: "pipeline status is not available in this server" }, 503);
    try {
      return c.json(await pipeline());
    } catch (error) {
      return c.json({ error: (error as Error).message }, 500);
    }
  });

  app.get("/api/keys", (c) => c.json(keyPresence(env ?? process.env)));
```

In `web/server/index.ts`, add `import { makeStatusProvider } from "./pipeline";` and replace `const app = makeApp({ dataDir, token, distDir });` with:

```ts
// `personalised-agents curate` passes the venv's interpreter and the repo
// root, so pipeline status runs the same Python, from the same directory.
const python = process.env.PA_PYTHON;
const repoRoot = process.env.PA_REPO_ROOT;
const pipeline = python && repoRoot ? makeStatusProvider({ python, repoRoot }) : undefined;
const app = makeApp({ dataDir, token, distDir, pipeline });
```

In `personalised_agents/curate/cli.py`, replace `env = {**os.environ, "CURATE_TOKEN": token}` with:

```python
    env = {
        **os.environ,
        "CURATE_TOKEN": token,
        # The server runs `status` (and, later, stages) with this venv's
        # Python, from the directory curate was started in.
        "PA_PYTHON": sys.executable,
        "PA_REPO_ROOT": str(Path.cwd()),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test && npx tsc --noEmit; cd .. && uv run pytest tests/test_curate_cli.py -q`
Expected: PASS; `tsc` prints nothing.

- [ ] **Step 5: Commit**

```bash
git add web/server/pipeline.ts web/server/keys.ts web/server/app.ts web/server/index.ts web/test/pipeline-api.test.ts personalised_agents/curate/cli.py tests/test_curate_cli.py
git commit -m "feat(curate): GET /api/pipeline and /api/keys; curate passes its interpreter"
```

---

### Task 10: The `pipeline` tab

**Files:**
- Create: `web/src/PipelineMode.tsx`, `web/test/pipeline-mode.test.tsx`
- Modify: `web/src/App.tsx`, `web/src/styles.css`, `web/test/modes.test.tsx`

**Interfaces:**
- Consumes: `GET /api/pipeline` (Task 9) in the spec §3 shape; `getJson` (`src/api.ts`); `guardedKey` (`src/keys.ts`).
- Produces: `App({ initialMode = "pipeline" })`; `Mode = "pipeline" | ReviewMode`; `PipelineMode({ openTab })`.

- [ ] **Step 1: Write the failing tests**

`web/test/pipeline-mode.test.tsx`:

```tsx
// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";

const step = (id: string, title: string, state: string, extra: Record<string, unknown> = {}) => ({
  id, title, state, summary: "", blocked_by: [], tab: null, hint: null, actions: [], ...extra,
});

const STATUS = {
  version: 1,
  next: {
    phase: "curate", step: "intent", kind: "review", title: "Review your intent narratives",
    summary: "12 of 12 to review", why: "They feed the cheat sheet and the training data.",
    action: null, tab: "intent", hint: null,
  },
  phases: [
    { id: "curate", title: "Curate data", state: "review", summary: "intent: 12 of 12 to review", steps: [
      step("extract", "extract", "done", { summary: "62,433 visits" }),
      step("intent", "intent", "review", { summary: "12 of 12 to review", tab: "intent" }),
    ] },
    { id: "evals", title: "Prepare evals", state: "blocked", summary: "eval set: needs a reviewed global card", steps: [
      step("evalset", "eval set", "blocked", { blocked_by: ["a reviewed global card"] }),
      step("modal", "modal", "ready", { summary: "not connected", actions: ["modal-connect"] }),
    ] },
    { id: "train", title: "Train", state: "blocked", summary: "synthesize: needs a reviewed global card", steps: [] },
    { id: "compare", title: "Compare", state: "blocked", summary: "adapter smoke: needs a trained adapter (train)", steps: [] },
  ],
  actions: {
    "modal-connect": {
      id: "modal-connect", label: "Connect Modal", command: "uv run modal token new",
      sends: "opens your browser to log in to Modal", cost: "free", keys: [],
    },
  },
  keys: { anthropic: true, together: false, openai: false, modal: false },
};

let calls: string[];
let failPipeline: boolean;

beforeEach(() => {
  calls = [];
  failPipeline = false;
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    calls.push(String(url));
    if (String(url).includes("/api/pipeline")) {
      return failPipeline
        ? new Response(JSON.stringify({ error: "status failed (exit 1): boom" }), { status: 500 })
        : new Response(JSON.stringify(STATUS), { status: 200 });
    }
    if (String(url).includes("/api/queue/")) {
      return new Response(JSON.stringify({ items: [], decided: 0, total: 0 }), { status: 200 });
    }
    throw new Error(`unexpected fetch ${url}`);
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("the app opens on the pipeline tab", async () => {
  render(<App />);
  expect(screen.getAllByRole("button")[0].textContent).toBe("pipeline");
  expect(screen.getByRole("button", { name: "pipeline" }).className).toBe("active");
  await screen.findByText("Next: Review your intent narratives");
  expect(screen.getByText("They feed the cheat sheet and the training data.")).toBeTruthy();
});

test("the current phase is expanded and others open on click", async () => {
  render(<App />);
  await screen.findByText("62,433 visits");
  expect(screen.queryByText("eval set")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: /Prepare evals/ }));
  expect(screen.getByText("needs: a reviewed global card")).toBeTruthy();
  expect(screen.getByText("uv run modal token new")).toBeTruthy();
});

test("the Next card opens the review tab", async () => {
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "open intent tab" }));
  await waitFor(() => expect(calls.some((url) => url.includes("/api/queue/intent"))).toBe(true));
  expect(screen.getByRole("button", { name: "intent" }).className).toBe("active");
});

test("r refreshes and n performs Next", async () => {
  render(<App />);
  await screen.findByText("Next: Review your intent narratives");
  fireEvent.keyDown(window, { key: "r" });
  await waitFor(() => expect(calls.filter((url) => url.includes("/api/pipeline")).length).toBe(2));
  fireEvent.keyDown(window, { key: "n" });
  await waitFor(() => expect(screen.getByRole("button", { name: "intent" }).className).toBe("active"));
});

test("the keys line shows presence only", async () => {
  render(<App />);
  await screen.findByText(/Anthropic ✓ · Together – · OpenAI – · Modal –/);
});

test("status error is shown", async () => {
  failPipeline = true;
  render(<App />);
  await screen.findByText(/Could not read the pipeline status/);
  expect(screen.getByText(/uv run personalised-agents status/)).toBeTruthy();
});
```

In `web/test/modes.test.tsx`, replace every `render(<App />);` with `render(<App initialMode="domains" />);` (these tests exercise the domains and pages tabs directly).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd web && npm test`
Expected: FAIL — `pipeline-mode.test.tsx` finds no "pipeline" button. (`modes.test.tsx` still passes: the old `App` ignores `initialMode` and already opens on domains.)

- [ ] **Step 3: Write the implementation**

`web/src/PipelineMode.tsx`:

```tsx
import { useCallback, useEffect, useState } from "react";
import { getJson } from "./api";
import type { Mode } from "./App";
import { guardedKey } from "./keys";

interface PipelineStep {
  id: string;
  title: string;
  state: string;
  summary: string;
  blocked_by: string[];
  tab: string | null;
  hint: string | null;
  actions: string[];
}
interface PipelinePhase { id: string; title: string; state: string; summary: string; steps: PipelineStep[] }
interface PipelineAction { id: string; label: string; command: string; sends: string; cost: string }
interface PipelineNext {
  phase: string | null;
  kind: "review" | "run" | "blocked" | "done";
  title: string;
  summary: string;
  why: string;
  action: string | null;
  tab: string | null;
  hint: string | null;
}
interface PipelineStatus {
  next: PipelineNext;
  phases: PipelinePhase[];
  actions: Record<string, PipelineAction>;
  keys: Record<string, boolean>;
}

const GLYPH: Record<string, string> = { done: "✓", review: "●", ready: "▶", blocked: "·", stale: "!", running: "…" };
const KEY_LABELS: [string, string][] = [["anthropic", "Anthropic"], ["together", "Together"], ["openai", "OpenAI"], ["modal", "Modal"]];
const REVIEW_TABS = new Set(["domains", "pages", "examples", "intent"]);
const ACTIONABLE = new Set(["review", "ready", "stale"]);

export function PipelineMode({ openTab }: { openTab: (mode: Mode) => void }) {
  const [status, setStatus] = useState<PipelineStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<string> | null>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus((await getJson("/api/pipeline")) as PipelineStatus);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const reviewTab = status?.next.kind === "review" && status.next.tab && REVIEW_TABS.has(status.next.tab)
    ? (status.next.tab as Mode)
    : null;

  useEffect(() => {
    const onKey = guardedKey((key) => {
      if (key === "r") void refresh();
      else if (key === "n" && reviewTab) openTab(reviewTab);
    });
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [refresh, reviewTab, openTab]);

  if (error) {
    return (
      <div className="card">
        <p className="flags">Could not read the pipeline status: {error}</p>
        <p className="meta">Run <code>uv run personalised-agents status</code> in a terminal to see why.</p>
      </div>
    );
  }
  if (!status) return <p className="progress">reading pipeline status…</p>;

  const current = status.next.phase ?? status.phases.find((p) => p.state !== "done")?.id ?? null;
  const open = expanded ?? new Set(current ? [current] : []);
  const toggle = (id: string) => {
    const next = new Set(open);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    setExpanded(next);
  };
  const next = status.next;
  const nextAction = next.action ? status.actions[next.action] : undefined;

  return (
    <>
      <div className="card next">
        <h2>Next: {next.title}</h2>
        {next.summary && <p className="meta">{next.summary}</p>}
        <p className="summary">{next.why}</p>
        {next.hint && <p className="summary">{next.hint}</p>}
        {reviewTab && <button onClick={() => openTab(reviewTab)}>open {reviewTab} tab</button>}
        {nextAction && (
          <p className="meta">
            run <code>{nextAction.command}</code> · {nextAction.cost} · sends: {nextAction.sends}
          </p>
        )}
      </div>
      {status.phases.map((phase, index) => (
        <div key={phase.id} className="phase">
          <button className="phase-title" onClick={() => toggle(phase.id)}>
            {index + 1} {phase.title}{" "}
            <span className="meta">{GLYPH[phase.state] ?? ""} {phase.summary}</span>
          </button>
          {open.has(phase.id) && (
            <ul className="steps">
              {phase.steps.map((step) => (
                <li key={step.id} className="step">
                  <span className="glyph">{GLYPH[step.state] ?? "?"}</span>
                  <span className="step-title">{step.title}</span>{" "}
                  <span className="meta">
                    {step.state === "blocked" ? `needs: ${step.blocked_by.join(", ")}` : step.summary}
                  </span>
                  {step.state === "review" && step.tab && REVIEW_TABS.has(step.tab) && (
                    <button className="link" onClick={() => openTab(step.tab as Mode)}>review</button>
                  )}
                  {ACTIONABLE.has(step.state) && step.actions.map((id) =>
                    status.actions[id] ? <code key={id} className="cmd">{status.actions[id].command}</code> : null,
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      ))}
      <p className="keys">
        {KEY_LABELS.map(([id, label]) => `${label} ${status.keys[id] ? "✓" : "–"}`).join(" · ")}
        {"   "}<kbd>n</kbd> next · <kbd>r</kbd> refresh
      </p>
    </>
  );
}
```

`web/src/App.tsx` — replace the imports, types and `App` (leave `ModeView` as it is, typing its prop as `ReviewMode`):

```tsx
import { useEffect, useState } from "react";
import { DomainsMode } from "./DomainsMode";
import { ExamplesMode } from "./ExamplesMode";
import { IntentMode } from "./IntentMode";
import { guardedKey } from "./keys";
import { PagesMode } from "./PagesMode";
import { PipelineMode } from "./PipelineMode";
import { useReview } from "./useReview";

export type ReviewMode = "domains" | "pages" | "examples" | "intent";
export type Mode = "pipeline" | ReviewMode;
const MODES: Mode[] = ["pipeline", "domains", "pages", "examples", "intent"];

export function App({ initialMode = "pipeline" }: { initialMode?: Mode }) {
  const [mode, setMode] = useState<Mode>(initialMode);
  return (
    <div className="shell">
      <div className="tabs">
        {MODES.map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      {mode === "pipeline" ? <PipelineMode openTab={setMode} /> : <ModeView key={mode} mode={mode} />}
    </div>
  );
}

function ModeView({ mode }: { mode: ReviewMode }) {
```

Append to `web/src/styles.css`:

```css
.next { margin-bottom: 1.2rem; }
.next button, .step .link { margin-top: 0.4rem; padding: 0.2rem 0.7rem; border: 1px solid #ccc; background: #fff; cursor: pointer; font: inherit; }
.step .link { margin: 0 0 0 0.5rem; padding: 0 0.5rem; font-size: 0.8rem; }
.phase { margin: 0.2rem 0; }
.phase-title { display: block; width: 100%; text-align: left; padding: 0.45rem 0; border: none; border-bottom: 1px solid #ddd; background: none; cursor: pointer; font: inherit; }
.steps { list-style: none; margin: 0.4rem 0 0.8rem; padding-left: 1.2rem; }
.step { margin: 0.3rem 0; }
.glyph { display: inline-block; width: 1.3rem; }
.step-title { display: inline-block; min-width: 9rem; }
.cmd { display: block; margin: 0.15rem 0 0 1.3rem; color: #666; font-size: 0.85rem; }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd web && npm test && npx tsc --noEmit`
Expected: PASS (all 13 files); `tsc` prints nothing.

- [ ] **Step 5: Commit**

```bash
git add web/src/PipelineMode.tsx web/src/App.tsx web/src/styles.css web/test/pipeline-mode.test.tsx web/test/modes.test.tsx
git commit -m "feat(curate): pipeline tab — Next, phases, steps, keys (read-only)"
```

---

### Task 11: README

**Files:**
- Modify: `README.md`, `tests/test_repo_hygiene.py`

**Interfaces:**
- Consumes: the `status` command and the tab as built.
- Produces: documentation only.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_repo_hygiene.py`:

```python
def test_readme_documents_status_and_the_pipeline_tab():
    readme = (REPO / "README.md").read_text()
    assert "uv run personalised-agents status" in readme
    assert "pipeline tab" in readme
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_repo_hygiene.py -q`
Expected: FAIL on `test_readme_documents_status_and_the_pipeline_tab`.

- [ ] **Step 3: Update the README**

In `README.md`, directly after the Quick start's `uv sync` block, add:

````markdown
Where am I? At any point:

    uv run personalised-agents status

lists the four phases — curate data, prepare evals, train, compare — with
each step's state and the one thing to do next (and what it costs and
sends). `personalised-agents curate` opens on a pipeline tab showing the
same thing; review steps link straight to their tab.
````

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_repo_hygiene.py -q && uv run pytest -q && cd web && npm test`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_repo_hygiene.py
git commit -m "docs: README — status and the pipeline tab"
```

---

## After merge — on the real data, not part of any task

1. `uv run personalised-agents status` on the real `data/` — it should say: review 12 intent narratives. Note how long it takes (the spec's budget is about a second).
2. `uv run personalised-agents curate` — the app opens on the pipeline tab; "open intent tab" goes to the narratives.
3. Plan 7b (run from the app) builds on `pipeline/actions.py` and `/api/pipeline` as they are here.
