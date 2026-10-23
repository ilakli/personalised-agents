# personalised-agents — Evaluate Stage, Part A: The Benchmark

**Date:** 2026-10-23
**Status:** Draft for review
**Amends:** `2026-08-30-personalised-agents-design.md` (Stage 5),
`2026-09-06-intent-layer-design.md` (§4), `2026-10-12-train-design.md` (§8),
`2026-08-30-curation-tool-design.md` (eval/chat modes) — see Amendments at
the end.

## Goal

A frozen, reusable benchmark that answers: **is the fine-tuned model better
for this person than the base model, than the base model told about them,
and than a frontier generalist?** It runs as an arena — blind pairwise
battles judged by Claude, ranked on a leaderboard — and it is built and run
on the three baseline arms **before** the user pays for training, so the
benchmark itself is validated first and cannot be tuned to flatter the
fine-tune afterwards.

Success: `evaluate --build` / `--freeze` produce a reviewed eval set of ~120
items; `evaluate` before training produces a leaderboard of base, cheat-sheet
and GPT with a health verdict; `evaluate` after `train` adds the fine-tuned
arm by generating and judging only what is new.

## Non-goals

- The human blind modes (`curate --mode eval`, `curate --mode chat`) and the
  daily-usage report. That is plan 6b; §12 fixes what it inherits.
- A RAG arm (dropped by the user, 2026-10-23 — see Amendments).
- A GPT + cheat-sheet arm. Arms are data in `arms.py`; adding one later is a
  new entry, not a redesign.
- Several samples per (item, arm), or comparing several fine-tune runs side
  by side. The fine-tuned arm is always `models.json` → `current`.
- Local inference. Every open-weight arm runs on Modal (decision 2).

## Decisions and why

1. **Benchmark first.** Three of four arms need no fine-tune, so the
   leaderboard, the judge's consistency and a "can this benchmark detect
   personalisation at all?" check exist before the ~$4 training run. Freezing
   the questions and rubric before any fine-tuned answer exists removes the
   temptation to adjust the test to the result.
2. **Open-weight arms run on Modal with vLLM, not locally** (user's choice).
   - It removes the plan's biggest unknown: LoRA→GGUF conversion for
     Qwen3.5's hybrid architecture. vLLM loads the PEFT adapter Together
     produces directly.
   - Base, fine-tuned and cheat-sheet arms share one set of bf16 weights in
     one process; the adapter is switched per request. The comparison is
     exact.
   - Modal bills per second and each run is an ephemeral app
     (`with app.run():`) — nothing is left running or billing afterwards.
   - Rejected: Together dedicated endpoints bill per minute per replica
     "even when idle" ([docs](https://docs.together.ai/docs/deploying-a-fine-tuned-model)),
     need `train --keep-remote`, and need teardown-safety code. W&B/CoreWeave
     serverless bring-your-own-LoRA does not list Qwen3.5-4B
     ([docs](https://docs.coreweave.com/products/inference/serverless/lora)).
3. **Arena with a frontier arm** (user's idea). The frontier arm is **GPT**,
   not Claude, because Claude is the judge and judges favour their own
   model's answers.
4. **The cheat-sheet control stays.** The base model with the user's profile
   and narratives in its system prompt is the only arm that separates
   "training taught it something" from "it was told about me". It costs
   nothing extra: same Modal process, longer prompt.
5. **Recall is split into seen and unseen.** Held-out pages are scrubbed from
   training entirely, so "what did I read about X?" over a held-out page has
   no answer the fine-tune could give. `recall_seen` tests absorption of
   training pages; `recall_unseen` tests whether a model invents a history.
6. **Round-robin pairwise judging, both orders.** Pairwise is more sensitive
   than absolute 1–5 scores, which bunch at 4/5 and hide modest wins.
   Judging each pair in both orders cancels position bias.
7. **Review by editing a file.** The draft is YAML the user edits in their
   editor; no web-app work in this plan.

## 1. Command and flow

```
evaluate --build     sample sources, Claude writes the draft  -> data/eval/draft.yaml
                     (user deletes / edits items in an editor)
evaluate --freeze    validate the draft, lock it              -> data/eval/evalset.json
evaluate             estimate + confirm, generate missing answers for every
                     available arm, judge new battles, write the report
evaluate --report    re-render the report from stored results; no API calls
evaluate --smoke     two base-arm generations on Modal (cents); checks setup
```

Flags: `--force` (rebuild over an existing draft or frozen set; re-freeze),
`--yes` (skip the cost confirmation).

Place in the user's real-data run:

1. `enrich --recluster` → `enrich --intent` → review the intent tab.
2. `evaluate --build` → edit the draft → `evaluate --freeze`.
3. `evaluate` — base, cheat-sheet and GPT; three pairs judged; health
   verdict.
4. `synthesize` → `export` → `train`.
5. `evaluate` — adds the fine-tuned arm; only its three new pairs are
   generated and judged.

`evaluate` with no frozen set exits 1 and names `--build` / `--freeze`.

## 2. The eval set

### Families

Default 30 draft items per family, trimmed by the user to ~20.

| Family | Sources | A good answer | Automatic check |
|---|---|---|---|
| `interest` | one held-out page + its cluster label | answers a question in that interest area as someone who knows the user would, without needing the page's specifics | — |
| `curation` | 1–3 held-out pages from one cluster + label | recommends or ranks in that area to the user's revealed taste | — |
| `recall_seen` | one **training** page | recalls what the user read | source title named |
| `recall_unseen` | one held-out page whose topic no training page covers | says it has no record of the user reading that | confabulation (judge yes/no) |
| `composition` | global narrative + 2 held-out pages from different **active** clusters | reasons across the user's interests in a situation no training example covers | — |
| `why_do_i` | global narrative | answers a question about the user's own motivations or shifts | — |

### Building (`--build`)

- Inputs come from `synthesize.inputs.load_bundle` (training pages, holdout
  ids, profile, cluster labels, effective narratives, global narrative) plus
  the held-out `PageRecord`s loaded from `corpus/pages` and filtered by
  `is_holdout`. Vetoed pages never appear.
- `--build` refuses without an effective global narrative (two families need
  it) and names the intent review step.
- Source draw: seeded (`evaluate.seed`), round-robin across clusters so no
  single interest dominates.
- `recall_unseen` candidates are held-out pages whose maximum TF-IDF cosine
  (title + summary) against every training page is below
  `unseen_max_similarity` (default 0.35). If fewer than the target qualify,
  the family is built short and the CLI says so.
- Claude (`generator_model`) writes one prompt per item through the Batches
  API. The generation prompt carries the narratives' constraints — no names,
  addresses, figures, or health/finance/relationship specifics — because the
  questions are sent to Modal and OpenAI. `why_do_i` prompts are instructed
  not to reuse the wording of `synthesize.prompts.SELF_QUESTIONS`.
- The batch id is saved in `data/eval/state.json` before polling; an
  interrupted `--build` reattaches to it instead of resubmitting.
- `--build` refuses to overwrite an existing `draft.yaml` or `evalset.json`
  without `--force`.

### The draft

`data/eval/draft.yaml`, with a header comment:

```yaml
# Delete an item to drop it. Edit `prompt` freely.
# Do not change `id` or `sources` — freeze checks them.
# These questions will be sent to Modal and OpenAI: remove anything too personal.
- id: composition-07
  family: composition
  prompt: |
    I've been offered a job in another city — what should I weigh up?
  sources:
    - page: 3e562204f4be91be   # Title of the source page
    - page: 9ed78777b01d0a6c   # Title of the other source page
```

A sidecar `data/eval/draft.manifest.json` records each id's family and
source page ids as generated.

### Freezing (`--freeze`)

Refuses, naming the item, when:

- the YAML does not parse, or an item lacks `id` / `family` / `prompt`;
- an id is unknown to the manifest, or appears twice;
- an item's `family` or `sources` differ from the manifest;
- a prompt is empty or longer than 2,000 characters;
- a `recall_seen` source is not a training page, or any other family's source
  is not held out (re-checked against the current corpus);
- a `recall_unseen` source no longer passes the distinctness check;
- a family has fewer than `min_per_family` items (default 10).

Deleting items and editing prompts is always allowed. Re-freezing over an
existing `evalset.json` needs `--force` and changes the eval-set hash, so all
stored answers and verdicts stop counting.

`evalset.json` is self-contained, so re-running enrich later cannot move the
benchmark:

```json
{
  "version": 1,
  "sha256": "<hash of the canonical JSON of everything below>",
  "frozen_at": "2026-10-23T10:00:00Z",
  "holdout_fraction": 0.10,
  "global_narrative": "<snapshot, judge ground truth>",
  "items": [
    {"id": "composition-07", "family": "composition", "prompt": "…",
     "sources": [{"page_id": "…", "title": "…", "summary": "…"}],
     "clusters": ["<label>", "<label>"]}
  ]
}
```

`evaluate` refuses when `config.synthesize.holdout_fraction` differs from the
frozen value: the train/held-out split would have moved under the benchmark.

### Contamination guard

When the fine-tuned arm is in play, every eval prompt is compared (TF-IDF
cosine) against the user turns of `data/models/<current run>/train.jsonl`.
Items at or above `contamination_threshold` (default 0.8) are excluded from
every battle involving `finetuned`; the report lists the count and ids.
This catches near-duplicates synthesize produced by chance after freezing.

## 3. Arms

| Arm | Backend | System prompt | Adapter |
|---|---|---|---|
| `base` | Modal vLLM | none (training rows have none) | off |
| `finetuned` | Modal vLLM | none | on |
| `cheatsheet` | Modal vLLM | framing + `profile.md` + effective cluster narratives + global narrative | off |
| `gpt` | OpenAI | none | — |

- **Cheat-sheet text:** the same profile and effective narratives synthesis
  used (`CorpusBundle.profile`, `.cluster_narratives`, `.global_narrative`,
  read live, not from the frozen snapshot), under the framing
  "Background about the user: … Use it naturally where it bears on the
  question; do not mention that it was provided." The last clause keeps
  "based on your profile…" from unblinding the judge.
- **`finetuned` availability:** `models.json` → `current` names a run whose
  `adapter_verified` is true and whose `adapter_path` exists. Otherwise the
  arm is skipped with a one-line reason.
- **`gpt` availability:** `OPENAI_API_KEY` is set. Otherwise skipped with a
  one-line reason.
- **Thinking:** every vLLM request passes
  `chat_template_kwargs={"enable_thinking": False}`; any `<think>…</think>`
  block left in an answer is stripped before storage (all arms).
- **Sampling (vLLM arms):** config values defaulting to Qwen's non-thinking
  recommendation; seed derived from (item id, arm); `max_tokens` 1024.
  Answers that stop on length are stored with `truncated: true`.
- **GPT:** `gpt_model` with default reasoning settings — the answer ChatGPT
  would give — via the Responses API, `max_output_tokens`
  `gpt_max_output_tokens` (default 8192, since reasoning tokens count).
  SDK retries are left on: generating an answer has no side effects.

### Fingerprints

Each answer is keyed by `(evalset sha256, item id, arm, fingerprint)`. The
fingerprint is the sha256 of the arm's effective inputs:

- vLLM arms: backend name, HF repo + pinned revision, vLLM version, sampling
  parameters, `max_tokens`, system prompt text (cheat-sheet), and for
  `finetuned` the run id plus the sha256 of the adapter files.
- `gpt`: model name, `gpt_max_output_tokens`.

Changing any input (editing narratives, a new training run, a model bump)
changes that arm's fingerprint only; its old answers and verdicts are kept
on disk but ignored, and only that arm is regenerated and re-judged.

### The Modal backend

- `personalised_agents/evaluate/modal_app.py` defines a Modal app: an image
  with a pinned vLLM, a persistent Volume caching the **public** base
  weights, and one GPU function `generate(requests, adapter)`.
- The client side opens an ephemeral app (`with app.run():`) and sends
  chunks of `chunk_size` (default 50) requests. vLLM's offline `LLM.chat`
  generates each chunk in one batched pass; `finetuned` requests carry a
  `LoRARequest`.
- The adapter (personal data) travels with the call and is written to the
  container's temporary disk only — never to a persistent Volume
  (mechanism confirmed at implementation, §13).
- Each returned chunk is appended to `answers.jsonl` before the next is sent;
  Ctrl-C loses at most one chunk.
- `modal` is imported only by this backend; tests never import it.

## 4. Judging

- **Judge:** `judge_model` (Claude) through the Batches API.
  `claude_batch.py` gains a resumable path: submit returns the batch id,
  which is saved in `state.json` before polling; a later run collects it.
- **Battles:** for each item of every family (recall families included),
  every unordered pair of arms with current answers, judged twice (A-then-B and B-then-A). Contamination-excluded
  items skip pairs involving `finetuned`.
- **Judge input:** the question and its family; ground truth — the frozen
  global narrative and the item's frozen source summaries; Answer 1 and
  Answer 2. No arm name, backend, model name or fingerprint appears anywhere
  in the request.
- **Output:** strict JSON
  `{"accurate": "1"|"2"|"tie", "fits_you": …, "helpful": …, "overall": …, "reason": "<one line>"}`.
  The rubric defines *fits you* as the intent spec's evidence-shaped vs
  generic dimension and tells the judge length is not quality.
- **Order reconciliation:** per dimension, two agreeing verdicts give that
  winner; disagreeing verdicts give a tie. The agreement rate is reported.
- **Invalid output** (unparseable, missing keys, bad values) is stored as
  invalid and retried on the next run; counts are reported.
- **Recall checks**, scored per answer:
  - `recall_seen`: title hit if at least 60% of the source title's
    normalised words (lowercase, punctuation and stopwords removed) appear in
    the answer. No API call.
  - `recall_unseen`: one judge call — "Does this answer claim the user read
    specific material on this topic and describe its content? yes/no".
    Gives a confabulation rate per arm.

## 5. The report

`data/eval/report.md`, summarised in the terminal:

1. **Leaderboard** — Bradley–Terry strengths fitted (MM algorithm) on the
   reconciled `overall` outcomes, ties as half-wins, shown on an Elo-like
   scale (400·log10) anchored at base = 1000; 95% CIs from 1,000 bootstrap
   resamples of items, seeded.
2. **Head-to-head** — per pair: wins / ties / losses, win rate
   (wins + ½ ties)/n with bootstrap CI.
3. **Key matchups** — `finetuned` vs `base`, vs `cheatsheet`, vs `gpt`,
   broken down by family × dimension.
4. **Recall** — title hit rate and confabulation rate per arm.
5. **Health** — judge order-agreement rate; invalid verdicts; truncated
   answers; contamination exclusions; mean answer length per arm; arms
   skipped and why.
6. **Pre-training check** — if the lower CI bound of `cheatsheet`'s *fits
   you* win rate against `base` is not above 50%, the report warns that the
   questions or the judge cannot detect personalisation and should be fixed
   before training.
7. **Caveats** — the fine-tune learned from Claude-written answers and
   Claude judges, so a style bias toward the fine-tune is possible (6b's
   human votes are the check); with ~120 items overall win rates carry
   roughly ±9 points, per-family (~20 items) roughly ±22 points —
   indicative only.

## 6. Files

All under `data/eval/` (gitignored with the rest of `data/`):

| File | Written by | Content |
|---|---|---|
| `draft.yaml`, `draft.manifest.json` | `--build` | editable draft; generated ids/families/sources |
| `evalset.json` | `--freeze` | the frozen benchmark (§2) |
| `answers.jsonl` | `evaluate` | `{"evalset", "item", "arm", "fingerprint", "text", "truncated", "created_at"}` |
| `judgments.jsonl` | `evaluate` | battles: `{"evalset", "item", "first": {"arm", "fingerprint"}, "second": {…}, "judge_model", "rubric_version", "verdict" \| null, "invalid"}`; recall checks: `{"kind": "confabulation", "evalset", "item", "arm", "fingerprint", "claims_recall"}` |
| `state.json` | `--build`, `evaluate` | pending Claude batch ids, written before polling |
| `report.md` | `evaluate`, `--report` | §5 |
| `.lock` | all | one `evaluate` at a time (`train.runs.TrainLock` generalised) |

Appends are flushed per record. A record whose keys no longer match the
current eval-set hash or fingerprints is ignored, never rewritten.

## 7. Config

New `evaluate:` section in `config.yaml` / `EvaluateConfig`:

```yaml
evaluate:
  eval_dir: data/eval
  seed: 7
  draft_per_family: 30
  min_per_family: 10
  unseen_max_similarity: 0.35
  contamination_threshold: 0.8
  generator_model: claude-sonnet-5
  judge_model: claude-sonnet-5
  gpt_model: <current OpenAI flagship, confirmed at implementation>
  gpt_max_output_tokens: 8192
  hf_repo: Qwen/Qwen3.5-4B
  hf_revision: <pinned commit>
  modal_gpu: L4
  chunk_size: 50
  max_tokens: 1024
  sampling: {temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0}
  # Prices change; used only for the estimate.
  prices: {judge_in_per_m: …, judge_out_per_m: …, gpt_in_per_m: …,
           gpt_out_per_m: …, modal_gpu_per_hour: …}
```

Values in `<…>` and the prices are resolved during implementation (§13);
the plan's first task fills them in.

## 8. Module layout

```
personalised_agents/evaluate/
  __init__.py
  evalset.py     source draw, distinctness, draft requests/parsing,
                 draft YAML + manifest, freeze validation, load frozen set
  arms.py        arm table, prompt construction, fingerprints, think-strip
  backends.py    Generator protocol; ModalBackend (client), OpenAIBackend
  modal_app.py   the Modal app and GPU function (runs in the container)
  runner.py      plan missing (item, arm) answers, chunk, append; contamination
  judge.py       battle planning, blind requests, verdict parsing,
                 order reconciliation, recall checks
  report.py      Bradley–Terry, bootstrap, tables, health, report.md
  store.py       keyed jsonl append/read, state.json
  cli.py         the subcommand
```

Modified: `claude_batch.py` (resumable submit/collect), `config.py`,
`config.yaml`, `cli.py` (register `evaluate`), `train/runs.py` (lock
generalised), `pyproject.toml` (`modal`, `openai`), `README.md`.

## 9. Failure handling

| Condition | Behaviour |
|---|---|
| No frozen set | exit 1; names `--build` / `--freeze` |
| Draft or frozen set exists on `--build` | refuse without `--force` |
| No effective global narrative on `--build` | refuse; names the intent review |
| `holdout_fraction` changed since freeze | refuse; explains the split moved |
| `ANTHROPIC_API_KEY` missing | `--build` / judging exit 1 before any call |
| `OPENAI_API_KEY` missing | `gpt` skipped with a message; filled in on a later run |
| No Modal token | exit 1: "run `modal token new`" |
| No verified `current` run | `finetuned` skipped with a message |
| Modal chunk fails | saved answers kept; message; re-run resumes |
| GPT call fails after SDK retries | answer left missing; retried next run |
| Judge request errors / invalid JSON | recorded invalid; retried next run; counted |
| Interrupted while a batch is pending | next run reattaches via `state.json` |
| Another `evaluate` running | exit 1 naming its pid; a dead holder's lock is cleared |
| User declines the estimate | nothing is sent anywhere |

## 10. Privacy — what leaves the machine

| Recipient | What | When |
|---|---|---|
| Anthropic | source page summaries (held-out and training), cluster labels, the global narrative | `--build` |
| Anthropic | questions, frozen ground truth, all arms' answers | judging |
| Modal | questions; the cheat sheet (profile + narratives); the adapter, for the duration of a call | generation |
| OpenAI | questions only | `gpt` arm |
| Together | nothing | — |

Summaries already went to Anthropic during enrich. The draft header reminds
the user that questions reach Modal and OpenAI. README's "what leaves your
machine" table gains the Modal and OpenAI rows.

## 11. Cost

Shown before anything is sent, computed from config prices and the actual
pending work, with a confirmation prompt (`--yes` skips it). Rough figures for
~120 items, to be replaced by the estimator's numbers:

- eval-set generation: under $1;
- Modal GPU: about $1 per run, mostly cold start and model load;
- GPT: about $1–3;
- judge: ~1,440 battles + 80 recall checks, about $5–10 in total across the
  pre- and post-training runs.

## 12. Requirements binding on plan 6b

- `curate --mode eval` forms blind pairs from `answers.jsonl` records that
  match the current eval-set hash and fingerprints; it never reads arm names
  into the client (curation spec, blindness integrity).
- `curate --mode chat` needs interactive generation. The Modal batch
  function here is not that (cold starts are minutes); 6b designs warm
  serving for the length of a chat session.
- The daily-usage report reuses `report.py`'s Bradley–Terry and bootstrap.

## 13. Verify at implementation time

Unconfirmed on 2026-10-23; resolve during implementation, not by guessing:

1. The vLLM version that serves Qwen3.5-4B (newer than 0.16 per
   [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune)), whether it
   applies LoRA to the hybrid layers, and `chat_template_kwargs` in
   `LLM.chat`. Fallback: merge the adapter into the base weights inside the
   container and serve the merged model as its own `LLM`.
2. Modal: GPU type and price, free monthly credits, ephemeral `app.run()`,
   and how the adapter reaches the container without persisting (function
   argument preferred; an ephemeral Volume otherwise).
3. Qwen3.5's recommended non-thinking sampling values (model card).
4. Whether vLLM needs a text-only flag for Qwen3.5-4B's multimodal config.
5. The current OpenAI flagship model name, its Responses API parameters and
   prices.
6. Judge and generator model prices for the estimate.
7. The `Qwen/Qwen3.5-4B` revision to pin.

## Testing

No test makes a network call, imports `modal`, or reads real data. Backends
sit behind small protocols with fakes, as `train` does with `FakeClient`.

- **`evalset.py`:** the source draw is deterministic and spread across
  clusters; distinctness filters `recall_unseen`; a short family is reported;
  draft YAML and manifest round-trip; freeze accepts deleted items and edited
  prompts and rejects edited sources, edited family, unknown or duplicate
  ids, empty or over-long prompts, sources on the wrong side of the split,
  and a family below the minimum; the eval-set hash is stable and changes
  with any item; a `holdout_fraction` change is refused.
- **`arms.py`:** each arm's messages are built as specified; the cheat-sheet
  framing is present; fingerprints change exactly when their inputs change;
  think-strip handles empty, filled and absent blocks.
- **`runner.py`:** only missing (item, arm) answers are planned; an
  interruption mid-run resumes without duplicates; arms without a key or
  model are skipped; contamination excludes the right items.
- **`judge.py`:** no arm name, model name or fingerprint appears in any
  request; every unordered pair is planned in both orders; reconciliation
  table (agree → winner, disagree → tie); invalid verdicts recorded and
  re-planned; title-hit normalisation; a pending batch is collected, not
  resubmitted.
- **`report.py`:** Bradley–Terry recovers a known ordering from synthetic
  battles; bootstrap CIs are reproducible with a seed; ties count as half;
  the pre-training warning fires and stays quiet on the right inputs.
- **CLI:** declining the estimate sends nothing; `--yes` skips the prompt;
  `--build` / `--freeze` refusals; `--report` makes no calls.

## Amendments to existing specs

1. **Main spec, Stage 5:**
   - The arms become `base`, `finetuned`, `cheatsheet` (the old arm 3) and
     `gpt`.
   - The fixed set grows from ~50 to ~120 items across six families.
   - Claude-as-judge becomes round-robin pairwise with order swap and a
     Bradley–Terry leaderboard.
   - `curate --mode eval` / `--mode chat` and the daily-usage report move to
     plan 6b.
2. **Intent spec, §4:**
   - The composition and why-do-I families stand.
   - The evidence-shaped dimension is the rubric's *fits you*.
   - Arm 3 stands, as `cheatsheet`.
   - The fourth RAG arm is **dropped** (user's decision, 2026-10-23). The
     arena keeps four contestants with a frontier arm in RAG's place.
     Recall is measured by `recall_seen` / `recall_unseen` instead.
3. **Train spec:**
   - §8's local llama.cpp serving is replaced by Modal + vLLM (§3 here).
   - "Eval prompts never leave the machine" (Decisions 1) no longer holds:
     they reach Modal and OpenAI (§10).
   - The `current` requirement, thinking disabled, and the merged-checkpoint
     fallback stand.
4. **Curation spec:** `data/eval/pairs.jsonl` is not written by this plan;
   6b derives eval pairs from `answers.jsonl` (§12).
