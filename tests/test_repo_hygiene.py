from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_gitignore_covers_personal_data():
    patterns = {
        line.strip()
        for line in (REPO / ".gitignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    for required in ("data/", "*.jsonl", "*.db", "*History*", ".env"):
        assert required in patterns, f"missing .gitignore rule: {required}"


def test_license_is_mit():
    assert "MIT License" in (REPO / "LICENSE").read_text()


def test_readme_documents_what_leaves_the_machine():
    readme = (REPO / "README.md").read_text().lower()
    assert "what leaves your machine" in readme
    assert "anthropic" in readme
    assert "together" in readme


def test_readme_documents_the_intent_step():
    readme = (REPO / "README.md").read_text()
    assert "enrich --intent" in readme
    assert "intent tab" in readme
    assert "--recluster" in readme


def test_readme_documents_the_train_step():
    readme = (REPO / "README.md").read_text()
    assert "personalised-agents train" in readme
    assert "TOGETHER_API_KEY" in readme
    assert "--keep-remote" in readme
    assert "data/models.json" in readme


def test_readme_documents_the_evaluate_step():
    readme = (REPO / "README.md").read_text()
    assert "personalised-agents evaluate --build" in readme
    assert "evaluate --freeze" in readme
    assert "evaluate --smoke" in readme
    assert "modal token new" in readme
    assert "OPENAI_API_KEY" in readme
    assert "**Modal**" in readme and "**OpenAI**" in readme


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


def test_readme_documents_status_and_the_pipeline_tab():
    readme = (REPO / "README.md").read_text()
    assert "uv run personalised-agents status" in readme
    assert "pipeline tab" in readme


def test_readme_describes_the_four_knows_you_task_types():
    readme = (REPO / "README.md").read_text()
    for word in ("advice", "decision", "honesty", "restraint"):
        assert word in readme
    assert "interest 30% / recall 25%" not in readme


def test_docs_describe_the_taste_step():
    readme = (REPO / "README.md").read_text()
    for needle in ("personalised-agents taste --build", "taste --profile", "taste tab", "style tab",
                   "names of your interest areas"):
        assert needle in readme
    design = (REPO / "docs" / "design.md").read_text()
    for needle in ("taste --build", "data/taste/", "style profile"):
        assert needle in design
    decomposition = (REPO / "docs" / "decomposition.md").read_text()
    for needle in ("`taste/`", "taste_vectors.json", "web/server/taste.ts"):
        assert needle in decomposition
