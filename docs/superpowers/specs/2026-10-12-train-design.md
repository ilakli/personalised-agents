# personalised-agents — Train Stage Design

**Date:** 2026-10-12
**Status:** Draft for review
**Amends:** `2026-08-30-personalised-agents-design.md` (Stage 4 train, Stage 5
serving, privacy) — see Amendments at the end.

## Goal

One command turns the exported `data/sft_dataset.jsonl` into a LoRA adapter
on local disk: train on Together AI, download the adapter to
`data/models/<run_id>/adapter/`, and leave nothing of the user's on Together
afterwards. The run is recorded in `data/models.json`, which the evaluate
stage (plan 6) reads.

Success: one real run produces a verified adapter directory and a
`models.json` entry, Together holds no files or model of the user's, and the
spend is Together's per-job minimum (~$4).

## Non-goals

- Serving or calling the fine-tuned model. That is plan 6; this spec only
  fixes what plan 6 inherits (§8).
- Hyperparameter sweeps. One run at a time; hyperparameters are config.
- Training on `preferences.jsonl` (DPO stays a documented future experiment).
- A multi-provider abstraction. Together is the only provider; the base
  model is one config value.

## Decisions and why

Research against Together's docs and SDK on 2026-10-12 changed two
assumptions in the main spec:

1. **Serverless LoRA inference is discontinued.** Fine-tuned models on
   Together now run only on dedicated endpoints (one H100 ≈ $5.49/hour,
   per-minute billing, ≥30 min idle timeout)
   ([LoRA vs full](https://docs.together.ai/docs/fine-tuning/lora-vs-full),
   [endpoint pricing](https://docs.together.ai/docs/dedicated-endpoints/pricing)).
   Two weeks of daily blind chat on an endpoint would cost an order of
   magnitude more than the whole pipeline. **Decision: train on Together,
   serve locally.** `train` downloads the adapter; plan 6 runs every arm on
   the user's machine from one quantized base, so all arms share weights and
   quantization, and eval prompts never leave the machine.
2. **Base model: `Qwen/Qwen3.5-4B`** (replacing Llama 3.1 8B Instruct, by
   the user's choice). LoRA-trainable on Together; supported by llama.cpp
   (`qwen35`, Feb 2026) and mlx-lm; ~2.7 GB at Q4_K_M, an estimated ~30 tok/s
   on an M4 (scaled from published llama.cpp M4 numbers, not measured). Known costs of the choice, carried into §8–§9: it is a hybrid
   architecture (Gated DeltaNet + full attention) whose LoRA→GGUF conversion
   fix landed only in llama.cpp v0.6.0 (2026-09-30); it is a reasoning
   model, so training rows without reasoning render with an empty
   `<think></think>` block and every arm must run with thinking disabled;
   the adapter archive's layout is undocumented.

Cost: LoRA training is $0.34 per 1M tokens with a **$4.00 minimum per job**
([pricing](https://docs.together.ai/docs/fine-tuning/pricing)). ~3,200 rows ≈
800K tokens/epoch; 3 epochs ≈ $0.82, so the minimum applies. Failed jobs are
refunded; cancelled jobs pay for completed steps.

## 1. Command and flow

```
personalised-agents train [--yes] [--keep-remote] [--force]
personalised-agents train --status     # one-shot snapshot; retries pending deletions
personalised-agents train --cancel     # cancel the in-flight run, then clean up
```

Bare `train` either resumes the in-flight run or starts a new one. At most
one run is non-terminal at any time.

1. **Local checks, no network.** `TOGETHER_API_KEY` is set (checked before
   any work). The dataset exists and every row is well-formed: a `messages`
   list, roles alternate starting with `user` (an optional leading `system`
   is allowed), the last message is `assistant`, no content is empty.
   Malformed rows are listed with line numbers (first 10) and the command
   exits 1. A warning — not a refusal — if `decisions.jsonl` or
   `sft_candidates.jsonl` is newer than the dataset ("re-run export?").
2. **Resume first.** If a non-terminal run exists, `train` resumes it from
   its phase (§3) regardless of whether the dataset has since changed, and
   says so if it has ("run `train` again after this finishes to train on the
   new dataset").
3. **No double runs.** Otherwise compute the run identity (§3). If a `done`
   run with the same identity exists, print its adapter path and exit 0;
   `--force` trains again as a new run.
4. **Split and estimate.** Deterministic validation split (§2). Token
   estimate: characters ÷ 4 per row. Cost estimate:
   `max(min_charge_usd, (train_tokens × epochs + val_tokens × n_evals) ×
   price_per_million_tokens ÷ 1e6)`, labelled an estimate.
5. **Confirm.** Print rows (train / validation), estimated tokens and cost,
   base model, and "→ uploaded to Together AI; deleted after training". Require
   a typed `y`; anything else exits 0 with nothing uploaded. `--yes` skips
   the prompt.
6. **Upload.** Record the run (phase `uploading`), write the split files to
   `data/models/<run_id>/`, and upload both, saving each file id the moment
   Together returns it. Each upload waits for Together's server-side check;
   a rejection fails the run with Together's reason and deletes whatever was
   uploaded.
7. **Launch.** Create the LoRA job and save its id (phase `training`)
   before doing anything else.
8. **Wait.** Poll every `poll_seconds`; print status changes and new job
   events (step, training loss, validation loss). Ctrl-C prints "detached —
   the job keeps running on Together; re-run `train` to reattach" and exits
   130 with state intact.
9. **Download.** Fetch the adapter archive (`.tar.zst`), extract it into
   `data/models/<run_id>/adapter/`, delete the archive, and verify the layout
   (§6). A verified adapter moves `current` to this run.
10. **Clean up.** Delete the uploaded training and validation files, then —
    unless `--keep-remote` or verification failed — the trained model, then
    the job record. The run ends `done`.

## 2. Config

A new `train:` section in `config.yaml` (a `TrainConfig` dataclass, same
pattern as the other stages):

```yaml
train:
  base_model: Qwen/Qwen3.5-4B
  epochs: 3
  learning_rate: 0.0001
  # Set explicitly: Together's SDK changed its default rank in Sep 2026.
  lora_r: 16
  lora_alpha: 32
  # Share of dataset rows uploaded as a validation file (loss curve only).
  # 0 disables the split.
  validation_fraction: 0.05
  # Validation-loss checkpoints across the run.
  n_evals: 5
  poll_seconds: 30
  # Prices change — check together.ai/pricing. Used only for the estimate.
  price_per_million_tokens: 0.34
  min_charge_usd: 4.00
  models_path: data/models.json
  models_dir: data/models
```

The dataset path is `synthesize.dataset_path` (where export writes it).

**Validation split.** Rows are ordered by the sha256 of their canonical
JSON; the first `round(n × validation_fraction)` go to validation, the rest
to training. Deterministic, independent of file order, and exact. If that
rounds to 0, no validation file is uploaded and `n_evals` is not sent.

Loss is masked by Together's default (`train_on_inputs="auto"`: assistant
tokens only); the spec does not override it. Batch size is Together's
default. The job `suffix` is the constant `personalised-agents` — never
anything derived from user data, since it appears in the model name.

## 3. The run record

`data/models.json`, rewritten atomically (temp file + rename) after every
state change:

```json
{"current": "20261012-153000-a1b2c3",
 "runs": [{
   "run_id": "20261012-153000-a1b2c3",
   "identity": "<sha256>",
   "created_at": "2026-10-12T15:30:00Z",
   "base_model": "Qwen/Qwen3.5-4B",
   "hyperparams": {"epochs": 3, "learning_rate": 0.0001, "lora_r": 16,
                   "lora_alpha": 32, "n_evals": 5, "validation_fraction": 0.05},
   "dataset": {"sha256": "…", "train_rows": 3040, "validation_rows": 160},
   "estimate": {"tokens": 2400000, "usd": 4.00},
   "phase": "uploading",
   "job_status": null,
   "job_id": null, "training_file_id": null, "validation_file_id": null,
   "model_object_id": null,
   "adapter_path": null, "adapter_verified": false,
   "remote": {"pending_deletions": [], "kept_reason": null},
   "error": null
 }]}
```

- **`run_id`** is `<UTC timestamp>-<first 6 hex of identity>`: readable,
  unique even under `--force`.
- **`identity`** is the sha256 of the canonical JSON (the decisions store's
  rules) of `dataset_sha256`, `base_model`, `epochs`, `learning_rate`,
  `lora_r`, `lora_alpha`, `validation_fraction` and `n_evals`, with numeric
  values rendered as strings so the payload holds no floats. Any change to
  the dataset or one of these settings yields a new identity; `poll_seconds`
  and the price settings do not.
- **`phase`** is local and drives resumption:

  | Phase | Resumed by |
  |-------|------------|
  | `uploading` (no job yet) | deleting any recorded file ids and marking the run `failed` ("interrupted before launch"); the flow then continues from step 3 as a fresh run, re-confirming |
  | `training` | polling the job |
  | `downloading` | retrying the download and verification |
  | `cleaning` | retrying the outstanding deletions |
  | `done` / `failed` / `cancelled` | terminal; only `pending_deletions` are retried |

- **`job_status`** mirrors Together's last-seen status (`pending`,
  `queued`, `running`, `compressing`, `uploading`, `cancel_requested`,
  `cancelled`, `error`, `completed`).
- **`current`** names the newest run with `adapter_verified: true`. It
  never points at an unverified adapter. Plan 6 reads it.
- **`remote.pending_deletions`** lists every remote object (`file`,
  `model`, `job` + id) not yet confirmed deleted. Every `train` and
  `--status` invocation retries these first; `--status` prints any that
  remain.

Local files per run, all under gitignored `data/`:
`data/models/<run_id>/train.jsonl`, `validation.jsonl` (exactly what was
uploaded, kept for audit) and `adapter/`.

A lock file, `data/models/.train.lock` (created exclusively, holds the pid),
makes a second concurrent `train`/`--cancel` refuse. A lock whose pid is no
longer alive is removed with a note.

## 4. The Together client

`personalised_agents/together_client.py`, mirroring `claude_batch.py`: one
narrow seam, and the only code that touches Together.

```python
class FineTuneClient(Protocol):
    def upload(self, path: Path) -> str: ...        # waits for Together's check; raises UploadRejected(reason)
    def create_job(self, *, training_file: str, validation_file: str | None,
                   model: str, n_epochs: int, learning_rate: float,
                   lora_r: int, lora_alpha: int, n_evals: int | None,
                   suffix: str) -> str: ...
    def find_jobs(self, training_file: str) -> list[str]: ...  # reattach after an interrupted launch
    def job(self, job_id: str) -> JobState: ...      # status, model_object_id, error message
    def events(self, job_id: str) -> list[JobEvent]: ...
    def cancel(self, job_id: str) -> None: ...
    def download_adapter(self, job_id: str, dest: Path) -> None: ...  # fetch .tar.zst, extract into dest
    def delete_file(self, file_id: str) -> None: ...
    def delete_model(self, model_object_id: str) -> None: ...
    def delete_job(self, job_id: str) -> None: ...
```

`TogetherFineTuneClient` implements it on the `together` SDK (v2 — keyword
arguments only, unused arguments omitted rather than passed as `None`). Its
constructor calls `require_env("TOGETHER_API_KEY")` and accepts an injected
SDK object for tests. Transient network errors are retried with backoff
inside the client (3 attempts); a persistent failure raises. The SDK's own
retries are turned off (`max_retries=0`): it would re-send a timed-out
`create`, launching and billing a second job. `create_job` is never retried.

Archive extraction uses `tarfile` with the `data` extraction filter, so an
archive member cannot write outside `dest`.

New dependencies: `together>=2.40`, `zstandard` (Python 3.12 has no
standard-library zstd).

## 5. Module layout

```
personalised_agents/
  together_client.py   # the seam (§4)
  train/
    __init__.py
    cli.py       # argparse, confirm prompt, output; make_client() factory tests replace
    dataset.py   # row checks, deterministic split, token/cost estimate — pure
    runs.py      # models.json load/save, identity, run selection, lock — pure + filesystem
    flow.py      # the phase machine: resumes a run from its phase, drives the client
```

`cli.py` registers `train` in `personalised_agents/cli.py` alongside the
other stages.

## 6. Failure handling

| Situation | Behaviour |
|-----------|-----------|
| Missing key, missing or malformed dataset | Exit 1 before any network call; bad rows listed |
| Confirmation declined | Exit 0, nothing uploaded, no run recorded |
| Ctrl-C during upload | Next `train` deletes partial uploads, marks that run `failed`, and starts over from the confirm step |
| Upload rejected by Together | Run `failed` with Together's reason; uploaded files deleted |
| Launch refused by Together (a 4xx, or the SDK's own setting checks) | Run `failed` with Together's reason; uploaded files deleted |
| Launch interrupted or timed out (outcome unknown) | The next `train` or `--cancel` looks the job up by its training file and reattaches; it never launches a second one. The SDK's own retries are off, so a timed-out launch is never re-sent |
| Job ends `error` | Run `failed` with Together's message and the last 5 events; files and the job record deleted |
| `--cancel` | Cancel the job (or abort the upload, or abandon a download that keeps failing), wait for `cancelled`, delete files and the job record (and the model, unless `--keep-remote`); run `cancelled` |
| Polling keeps failing after retries | Detach with a message; the job keeps running; state intact |
| Download or extraction fails | Run stays `downloading`; the uploaded files are already deleted (training is over); the remote model is kept; the next `train` retries, `--cancel` gives up |
| Adapter layout unexpected | Run ends `done` with `adapter_verified: false`; remote model and job kept with `kept_reason`; `current` unchanged; warning printed |
| A deletion fails | Recorded in `pending_deletions`; retried by every later `train`/`--status` |
| Lock held by a live process | Refuse with the holder's pid |

**Adapter verification:** after extraction, `adapter/` (searched one
directory level deep, since the archive layout is undocumented) must contain
`adapter_config.json` and `adapter_model.safetensors`. The found layout is
recorded in the run.

## 7. Privacy

- What leaves the machine: `train.jsonl` and `validation.jsonl` — the
  exported, reviewed dataset (which embeds kept intent narratives) — to
  Together AI, after the typed confirmation. Nothing else; `preferences.jsonl`
  never leaves.
- Together stores uploaded files until they are deleted
  ([zero data retention](https://docs.together.ai/docs/zero-data-retention));
  `train` deletes them, and the trained model and job record, once the adapter
  is verified locally. `--keep-remote` opts out of deleting the model and
  job; uploaded files are always deleted.
- Together does not train on customer data by default (opt-in).
- No inference runs on Together, so no prompts or responses are logged there.

## 8. Requirements binding on plan 6

- The fine-tuned arm uses the run named by `models.json` → `current`.
- All arms run locally from one quantized base. Expected path: llama.cpp
  ≥ v0.6.0 `llama-server` with a Q4_K_M `Qwen3.5-4B` base and the adapter
  converted by `convert_lora_to_gguf.py`, applied per request (`lora` scale 1
  for the fine-tuned arm, 0 for the base, profile-in-context and RAG arms).
  Plan 6 verifies this path first and may substitute mlx-lm.
- Every arm runs with thinking disabled (`enable_thinking=false`), matching
  how training rows are rendered.
- Fallback if adapter conversion fails: retrain with `--keep-remote` and
  build the local model from Together's merged checkpoint.

## 9. Verify at implementation time

Unconfirmed in docs on 2026-10-12; resolve during implementation, not by
guessing:

1. Exact `together` 2.40 names: `fine_tuning.create` parameters,
   `fine_tuning.content(..., checkpoint="adapter")`, `beta.models.delete`,
   `fine_tuning.delete`, the file `processing_status` values, and the
   result-model field (`model_object_id` vs `api_model_object_id`).
2. Whether deleting a job also deletes its model (if so, step 10 skips
   `delete_model`).
3. The adapter archive's actual layout — checked on the first real run.
4. How Together renders a Qwen3.5 training row (`tg fine-tuning preview` on
   one row): confirm the empty `<think></think>` block.
5. The LoRA price tier for a 4B model (update `price_per_million_tokens`).

## Testing

No test makes a network call or reads real data.

- **`dataset.py`:** row-check cases (role order, optional system, empty
  content, trailing user); the split is deterministic, order-independent,
  exact, and off at 0; the estimate honours the minimum charge and counts
  validation tokens × `n_evals`.
- **`runs.py`:** identity is stable for the same inputs and changes when the
  dataset or any hyperparameter changes; saves are atomic; the in-flight run
  is selected for resumption; `current` only moves for verified adapters;
  the lock refuses a live holder and clears a dead one.
- **`flow.py`** against a scripted fake client: the happy path to `done`;
  detach (simulated Ctrl-C) and resume from every phase; upload rejected; job
  error; cancel during upload and during training; download retry;
  unexpected adapter layout (remote kept, `current` unchanged); a failing
  deletion recorded and retried on the next invocation; `--keep-remote`.
- **CLI:** missing key → exit 1 with no client constructed; declining the
  prompt uploads nothing; `--yes` skips it; the stale-dataset warning; a
  completed identical run short-circuits without `--force`.
- **`together_client.py`:** missing key raises `MissingSecretError`; calls
  are made against an injected fake SDK object; extraction rejects an
  archive member that escapes `dest`.

## Amendments to existing specs

1. **Main spec, Stage 4:** base model `Qwen/Qwen3.5-4B` (config); the
   adapter is downloaded and remote artifacts deleted; "served from the same
   provider" and "serverless LoRA endpoint" are replaced by local serving
   (Together discontinued serverless LoRA).
2. **Main spec, Stage 5:** all arms run locally on one quantized base (§8);
   eval and chat prompts no longer leave the machine.
3. **Main spec, Architecture diagram:** "fine-tuned endpoint" becomes "local
   adapter (`data/models/`)".
4. **Main spec, Privacy:** adds the train upload, its confirmation, and
   post-training deletion (§7).
5. **Main spec, Open questions:** the base model is resolved (this spec).
6. **README:** a Stage 4 section, a "What leaves your machine" update, and a
   cost-table row for train (Together's $4 per-job minimum).
