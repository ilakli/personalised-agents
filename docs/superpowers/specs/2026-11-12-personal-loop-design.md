# personalised-agents — The Personal Loop

Date: 2026-11-12 · Status: draft, awaiting the owner's approval ·
Extends: `docs/design.md` (adds a taste step, a deployed model, and repeat
rounds to the four phases). Each project below gets its own spec in this
folder before it is planned; this page fixes what they share.

Lines marked **(call)** are choices made while writing this page, not
things the owner said. Everything else is the owner's.

## Why

When a lab post-trains a model, the lab's taste decides how the model
behaves for everyone: how long it answers, how it formats, what a default
presentation looks like. The owner wants that power in the hands of the
person using the model. The product is the tooling a lab has — evals,
labeling, training, deployment, refresh — run by one person on their own
data, ending in a hosted open model that is theirs.

Today the repo does one pass: browsing history → a LoRA fine-tune of
Qwen3.5-4B → a comparison report. It trains what the model *knows about
you*. It does not capture *how you want to be answered*, the model cannot
be talked to after the comparison, and there is no second round.

## The loop

```
 curate data ─→ eval set ─→ taste (this or that) ─→ baselines ─→ train ─→ compare ─→ deploy
      ▲                                                                │
      │                                                                ▼
 library (books, files)        refresh ◀── review flags ◀── use it, flag misses
```

Round 1 runs left to right. Every later round ("refresh") starts from
flags collected in real use, a few new picks, and any change to the
library, then trains, compares against the version in use, and replaces
it only if the person says so.

## Goals

1. **Taste.** Before the first training run the person makes 50–100
   "this or that" picks; the model they first talk to already answers
   their way.
2. **A model you can use.** The fine-tune is hosted, reachable from a chat
   tab in the local app and from any app that speaks the OpenAI chat API.
3. **Flag and refresh.** A reply the person dislikes becomes training data
   for the next round in one action. Refreshing is small and repeatable.
4. **Library.** The person adds their own files (books, notes). Each has a
   setting — in focus, background, off — that decides how much it shapes
   the model.

## Non-goals

- A coding model or OpenCode-quality agent work (dropped by the owner).
- Choosing among base models, an installer for other people, local
  hardware. The loop is built for one person on one laptop first **(call)**.
- Training a reward model, or RLHF. Direct chosen/rejected training (DPO)
  is not in round 1; see "Open at planning time".

## Anti-goals

- **Labeling that feels like a job.** A taste round takes about fifteen
  minutes; a refresh review takes less. If it needs more, the design is
  wrong.
- **A refresh that quietly makes the model worse.** No version replaces
  the one in use without a comparison the person has seen.
- **A model so styled it stops being useful.** The generic examples and
  the restraint type stay; style changes how answers look, not whether
  they are correct.
- **Leaning on a big lab.** See the rule below.

## The big-lab rule

The owner's decision: a frontier model may do *preparation* (summaries,
example generation, A/B pair generation, judging), and the product must
not come to depend on it.

What that means here **(call)**:

- Nothing in the *use* path touches a big lab: chat, library search, and
  flagging involve only the laptop and the hosted open model.
- **Preparation moves from Claude to OpenAI** (owner's decision, for
  cost). All preparation goes through one seam with the provider and model
  named in `config.yaml`, so it can be swapped again — including for an
  open model — without touching stages.
- Where a plain measurement will do (answer length, amount of markup),
  use it instead of a judge call.
- Every new thing that leaves the machine is approved first and listed in
  README's "What leaves your machine", as today.

## What the projects share

**One record for every preference.** A taste pick, an edited training
example, and a flagged reply are the same thing: a prompt, the answer the
person chose (or wrote), the answer they rejected, and optionally why.
They go in the existing append-only `data/decisions.jsonl` through
`curate/store`, as new modes `taste` and `flag` **(call)**. `export`
already writes `preferences.jsonl` in this shape; it becomes the one place
all three are gathered.

**The style profile.** A short written description of how the person
likes answers (length, formatting, what comes first, tone), derived from
their picks, shown to them, and editable — reviewed like the global card.
Stored at `data/corpus/style.md` **(call)**. It is used in three places:
the synthesis prompts (so every generated training example is written
that way), the cheat-sheet arm (so the comparison stays fair: the base
model is told the same thing), and the style score below. It does **not**
enter the judge's background for the existing pairwise battles **(call)**:
their rubric ("length is not quality") and the meaning of the leaderboard
stay as they are; style is scored in its own column.

**Versions.** `data/models.json` already records each training run. It
gains one pointer: which run is in use **(call)**. Compare, deploy and
rollback all read it.

## The six projects, in order

### 1. Land the page reader

The local run cannot proceed: pages on disk were written by branch `pr-1`
(worktree `~/Desktop/pa-pr1`, six commits ahead of `main`, none behind),
whose `PageRecord` has fields `main` does not know. Run both test suites
on `pr-1`, merge it (a fast-forward), confirm `personalised-agents status`
reads the corpus. No design needed. The merge waits for the owner's
explicit go-ahead; approving this page is not that go-ahead.

### 1b. Move preparation to OpenAI

Comes before taste, because taste triggers the largest preparation spend
(the pair pool and regenerating ~3,000 training examples).

- A preparation seam that stages call instead of `claude_batch` directly,
  with an OpenAI implementation using its batch interface; the Claude one
  stays as an alternative behind the same seam **(call)**.
- The rules carry over: strict JSON, no hidden reasoning in outputs, state
  saved before each remote call, an estimate and confirmation before
  spending. Estimates use OpenAI prices, checked at spec time.
- Prompts and validators were tuned against Claude. Each stage's prompt is
  re-checked on a small sample before a full run; expect some rework.
- Work already produced by Claude (page summaries, clusters) is kept, not
  redone **(call)**.
- README's "What leaves your machine" changes recipient for every
  preparation step.
- **The arena swaps roles** (owner's decision): the OpenAI model judges,
  and Claude becomes the frontier contestant, so no model judges its own
  family. Answering the eval questions as that contestant is Claude's only
  remaining job. This changes the judge and one arm, so existing
  judgments and that arm's answers are run again.

Done when: every preparation step runs on OpenAI from config alone, a
sample from each stage passes its validators at a rate close to today's,
and the arena runs with an OpenAI judge and a Claude contestant.

### 2. Taste

- **Pairs.** Each round shows one question and two answers that differ on
  purpose along one named axis: short / detailed, prose / headers and
  bullets, answer first / reasons first, blunt / cushioned, with or
  without caveats **(call: the axis list is a starting set)**. Questions
  come from the person's own clusters, in the advice and decision shapes
  the eval already uses, plus some general ones. The preparation model
  writes the pairs.
- **Picking.** A new tab in the curate app: A, B, or "neither" — which
  opens the closer answer for editing, so nobody writes from a blank page.
  Sides are shuffled; the axis is not shown. Keyboard-first like the other
  tabs.
- **Narrowing.** The whole pool of pairs — every axis in several settings,
  more than will be shown — is generated once, in one batch, before the
  person sits down **(call)**. Narrowing happens on the laptop with no
  further calls: after each twenty or so picks, axes answered consistently
  are retired and unclear ones are drawn again from the pool in a
  different setting. About sixty picks, one sitting. Unshown pairs are an
  accepted cost.
- **Profile.** After the last pick the style profile is drafted from the
  picks (one preparation call) and reviewed. Edited "neither" answers
  count as evidence for it.
- **Into training.** `synthesize` reads the profile; examples are
  generated in that style rather than rewritten afterwards **(call)** —
  the run has to regenerate its examples anyway. In round 1 taste reaches
  training *only* through the profile: the picked answers themselves are
  not training rows **(call)**; `export` just gathers them into
  `preferences.jsonl`. (Flags are different — project 4.)
- **Style score.** Two separate checks **(call)**:
  1. *Does the profile describe the person?* About a fifth of the pool's
     questions are set aside before picking begins; narrowing and the
     profile never see their picks. The report says how many of those
     picks the profile predicts (for example "10 of 12"). "Neither" picks
     in this slice are left out of the count. A small number, reported as
     a count, not a percentage.
  2. *Does the model follow the profile?* Every arm's answers to the
     existing frozen eval questions are scored against each settled axis
     of the profile — by measurement where the axis allows it (length,
     amount of markup, where the answer starts), by a judge call
     otherwise. This gives a style column over the full eval set with no
     extra labeling.
- **The eval set does not change.** No re-freeze, so answers already
  recorded stay valid. Adding the profile to the cheat sheet changes that
  one arm's fingerprint; its answers and the battles it is in are run
  again, with the usual estimate and confirmation.
- **Where it sits.** For a new run, taste comes after the eval set is
  frozen and before baselines, so nothing is paid for twice; `status`
  orders the steps that way. (The owner's run has not produced baselines
  yet.)

Done when: a person with a frozen eval set can spend about fifteen
minutes picking and end with a trained model whose report shows the
profile check and a style column for all arms.

### 3. Deploy and flag

- **Hosted model.** The adapter is served on Modal behind an
  OpenAI-compatible endpoint, protected by a key, asleep when unused (the
  first message after a pause waits for it to wake). Starting it is a paid
  step: estimate, then confirm.
- **Pass-through.** A local address that outside apps point at. It
  forwards to the hosted model and keeps every conversation on the laptop.
  This is what makes flagging possible from any app.
- **Chat tab.** In the curate app; talks through the pass-through.
- **Flag.** On any reply: "not this". The person may add a word on why and
  may write or edit what they wanted; neither is required at that moment.
  Stored as a `flag` record.

Left to this project's spec: whether the pass-through lives in the Node
server or a Python stage (the rule "network calls only behind the seams"
must hold either way), how conversations are stored, idle timeout and
cost display.

Done when: the person can chat with their model in the app, point one
outside chat app at it, and see a flagged reply in the decisions log.

### 4. Refresh

- **Review.** Flags queue in the labeling tool. For each, the person
  confirms or writes the answer they wanted (with generated alternatives
  to pick from). Flags without a chosen answer are kept as rejected-only.
- **Train.** Reviewed flags join the training set; the profile is
  re-derived if picks changed; a new run starts from the base model with
  the whole updated set **(call: retrain from base each round, not
  stacking adapters)**.
- **Compare.** The new version is measured against the one in use on the
  frozen eval, the style eval, and the flagged prompts themselves (does
  the new version still do the thing that was flagged).
- **Swap.** The person sees the comparison and chooses. The previous
  version stays available to roll back to.
- `status` learns rounds: after round 1 its "next" reflects refresh, not a
  finished pipeline.

Done when: a second round runs end to end from flags to a swapped
version, and rolling back works.

### 5. Library

- **Adding.** Drop files into the app (plain text, Markdown, EPUB, PDF
  **(call)**); text is extracted on the laptop.
- **Setting.** Each item is in focus, background, or off.
- **Same day.** Items that are not off are searchable by the assistant at
  once, on the laptop, without retraining; an answer that uses one says
  which.
- **At refresh.** Items in focus get a large share of new training
  examples built from their ideas applied to the person's questions;
  background items a small share; off, none. Turning an item off removes
  its examples from the next round.
- **Honest limit.** The trained model holds the gist of a book, not its
  exact passages, and cannot say which book shaped a sentence. Exact
  recall and attribution come from search. This is the same line
  `docs/design.md` already draws for browsing history.

Left to this project's spec: how search reaches the model (passages
added by the pass-through, or a tool the model calls), share sizes, and
how book text sent for example generation is approved.

Done when: a book added and set to focus is cited in an answer the same
day and, after a refresh, shows up in an answer with search turned off.

## Open at planning time

- **Direct chosen/rejected training.** Whether Together's fine-tuning
  supports it for this base model, and whether it beats training on the
  chosen side only, is checked when project 4 is specified. Until then
  pairs are kept, and only the chosen side trains.
- **Size of the base model.** Qwen3.5-4B stays for now. If the style and
  library goals outgrow it, that is a config change, not a redesign.

## Left to the builder

File and function names, queue and route details, prompt wording, batch
sizes within the ranges above, and test layout — following
`docs/decomposition.md`.
