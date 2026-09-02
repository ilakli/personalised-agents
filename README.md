# personalised-agents

Turn your own browser history into a personalized fine-tuned LLM, then measure
whether it actually beats the base model.

## What leaves your machine

Nothing, until you say so. Extraction and enrichment run entirely locally, and
enrichment stops at a review gate where you approve every domain by hand.

After you approve:

- **Anthropic** receives privacy-filtered page text and summaries, for
  synthesizing training examples.
- **Together AI** receives the synthesized training set, for fine-tuning.

Your raw history, and any domain you veto, never leaves the machine. All
personal artifacts live in `data/`, which is gitignored.

## Cost

Rough per-stage estimates, filled in as stages land. Total for one full run is
expected to be in the low tens of dollars.

| Stage | Estimate |
|-------|----------|
| extract | free (local) |
| enrich | roughly single-digit dollars for 1,500 page summaries on Haiku at batch pricing |
| curate | free (local) |
| synthesize | a few dollars (Sonnet, batched) |
| export | free (local) |

## Quick start

    uv sync

Stage 1 — read your local browser history into `data/history.jsonl`:

    uv run personalised-agents extract

It prints a per-browser summary (URLs, visits, date range) so you can see what
you are working with. Useful flags:

    --browser chrome        # limit to one browser; repeatable
    --takeout PATH          # merge a Google Takeout BrowserHistory.json
    --output PATH           # override config.yaml's output path

Chrome keeps roughly 90 days of history locally. For more depth, export your
history from Google Takeout and pass it with `--takeout`.

Multiple Chrome/Brave/Edge/Arc profiles (`Profile 1`, `Profile 2`, ...) are
picked up automatically alongside `Default`, each recorded under its own
label (e.g. `chrome[profile-1]`) so their sessions stay separate. On macOS,
if you see permission warnings, grant your terminal Full Disk Access (System
Settings → Privacy & Security → Full Disk Access).

Local extraction reads browser databases directly and only supports macOS
and Linux. On other platforms, use `--takeout` to merge a Google Takeout
export instead.

Stage 2 — build the corpus. First the local-only pass:

    uv run personalised-agents enrich --filter

This applies the privacy blocklist and writes `data/review/candidate_domains.json`.
Review the domains in the curation app below (nothing is fetched or uploaded
before you approve each one), then come back and finish enriching.

Stage 2½ — review your domains in the curation app (needs node + npm; the
only stage that does):

    uv run personalised-agents curate

Your browser opens a local, token-protected page (127.0.0.1 only — nothing
is served to the network). Keyboard: `k` keep, `v` veto, `s` skip, `u` undo.
Decisions land in `data/decisions.jsonl` (append-only; the one data/ file
worth backing up). The pages tab has content once `enrich --confirmed` has
built the corpus; page vetoes take effect in the synthesis stage.

Back in Stage 2, with your domains reviewed:

    export ANTHROPIC_API_KEY=...   # summaries use claude-haiku-4-5 via the Batches API
    uv run personalised-agents enrich --confirmed

Only explicitly kept domains are fetched. Output lands in `data/corpus/`
(page texts + summaries, interest clusters and trends in `profile.md`,
session trails in `trails.jsonl`). Cost: roughly single-digit dollars for
1,500 page summaries on Haiku at batch pricing.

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

## License

MIT
