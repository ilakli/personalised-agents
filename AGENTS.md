# Working on personalised-agents

Read before changing code:

- `docs/design.md` — what the system is, the four phases, and the rules every change keeps.
- `docs/decomposition.md` — which module owns what, import directions, and what to reuse instead of rebuilding.

Tests — run both before committing:

- `uv run pytest -q`
- `cd web && npm test`

Never commit anything from `data/` or any `*.jsonl` file; tests build their data in temporary directories with `docs.example.com` URLs. Secrets come from the environment only — the shell, or the git-ignored `.env` that every command loads at start; never commit it.
