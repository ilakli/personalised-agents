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

## Quick start

    uv sync
    uv run personalised-agents extract

## License

MIT
