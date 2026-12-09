# personalised-agents — System Design

What the system is, how its parts fit, and the rules every change keeps.
Read this before changing anything, and `docs/decomposition.md` before
adding a file. Each stage's detailed design lives in
`docs/superpowers/specs/`; this page is the map.

## Purpose

Turn one person's browser history into a LoRA fine-tune of an open
model (Qwen3.8-27B), and measure honestly whether it beats the base model,
the base model told about the person (the cheat sheet), and a frontier
model via blind human A/B evaluation. Anyone can run it on their own history; no personal data ever
enters the repo. It should also answer the way the person likes: length,
format, order, tone and caveats, learned from their own picks.

The model is a **"knows you" model**: it holds stable knowledge of the person
(taste, priorities, situation, how their interests shift) and uses it for
advice that fits them and as a thinking partner for their decisions. Training
examples and eval questions share four task types — advice, decision,
honesty, restraint (spec `2026-10-25-knows-you-design.md`). Exact facts about
what happened, and when, belong to tools in a later agent phase, not to the
weights.

## The four phases

| Phase | Steps (commands) | Produces |
|---|---|---|
| **1. Curate data** | `extract` → `enrich --filter` → review domains (curate) → `enrich --confirmed` (or `--recluster`) → `enrich --intent` → review intent (curate) → `enrich --intent` (global card) → review the global card | `data/corpus/`: pages, clusters, profile, trails, intent narratives |
| **2. Prepare evals** | `evaluate --build` → edit `data/eval/draft.yaml` → `evaluate --freeze` → `taste --build` → pick (curate) → `taste --profile` → review the style profile (curate) → `modal token new` → `evaluate --smoke` → `evaluate` (baselines) | a frozen eval set, a reviewed style profile, baseline answers, `report.md` |
| **3. Train** | `synthesize` → review flagged examples (curate) → `export` → `train` | `data/sft_dataset.jsonl`, `data/models/<run>/adapter/`, `data/models.json` |
| **4. Compare** | `evaluate --smoke` (with the adapter) → `evaluate` → blind human A/B votes in `curate` (`arena` tab) | blind human reveal scorecard + `report.md` (with optional `--claude-judge` for automated judging) |

`personalised-agents status` (and the app's `pipeline` tab) shows where a
run stands and what to do next.

## Files

```
data/history.jsonl                     extract
data/captures/*.json, capture_token    capture / import (local extension + AI chat exports)
data/browser_profile/                  enrich --browser-login (optional dedicated profile)
data/review/candidate_domains.json     enrich --filter
data/decisions.jsonl                   every review in the app (append-only)
data/corpus/pages/*.json               enrich --confirmed (text + summary)
data/corpus/{clusters.json,profile.md,trails.jsonl}
data/corpus/{intent.jsonl,intent_rejects.jsonl}   enrich --intent
data/sft_candidates.jsonl, synth_rejects.jsonl, holdout.json   synthesize
data/sft_dataset.jsonl, preferences.jsonl          export
data/models.json, data/models/<run>/               train
data/taste/{pool.jsonl,pool_rejects.jsonl,state.json,profile.json}   taste
data/eval/{draft.yaml,draft.manifest.json,evalset.json,answers.jsonl,
           judgments.jsonl,style.jsonl,state.json,smoke.json,report.md}   evaluate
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
- Nothing leaves the machine before the user approves it. README's
  "What leaves your machine" lists every recipient; add any new one there.
- Secrets come from the environment only: the shell, the git-ignored `.env`
  that `cli.main` loads at start (a value set in the shell wins), or the
  app's memory — never a committed file, never `config.yaml`, never a log line.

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
- Held-out taste pairs never feed narrowing or the style profile; they only
  check it. The judge's background never holds the style profile.

**Testing**
- No test makes a network call or reads real data; seams are faked at the
  CLI factories (`make_*_client`, `make_*_generator`), the web server's
  command runner is injected.
- Test first: a failing test for every behaviour and every bug fix.
