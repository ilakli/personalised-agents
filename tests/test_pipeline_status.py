import json
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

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
    assert set(status["actions"]) == {"modal-connect", "taste-build"}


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


def test_status_runs_as_a_module(tmp_path):
    """The curate app spawns `python -m personalised_agents.cli status --json`."""
    make_config(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "personalised_agents.cli", "status", "--json",
         "--config", str(tmp_path / "config.yaml")],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["next"]["action"] == "extract"


def test_a_status_failure_is_one_line_on_stderr(tmp_path, capsys, monkeypatch):
    make_config(tmp_path)

    def broken(config):
        raise KeyError("domains")

    monkeypatch.setattr("personalised_agents.pipeline.cli.build_status", broken)
    assert main(["status", "--config", str(tmp_path / "config.yaml"), "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "status failed: KeyError: 'domains'\n"


def test_status_blocks_the_step_whose_file_is_unreadable(tmp_path):
    config = make_config(tmp_path)
    write_lines(Path(config.extract.output_path), 5)
    write_domains(config, ["docs.example.com"])
    decisions = Path(config.enrich.decisions_path)
    decisions.parent.mkdir(parents=True, exist_ok=True)
    decisions.write_text('{"item_id": "a", "mo\n', encoding="utf-8")
    status = build_status(config, environ={"ANTHROPIC_API_KEY": "k"}, home=tmp_path)
    domains = status["phases"][0]["steps"][1]
    assert (domains["id"], domains["state"]) == ("domains", "blocked")
    assert "a readable" in domains["blocked_by"][0] and "decisions.jsonl" in domains["blocked_by"][0]
    assert status["phases"][0]["summary"].startswith("domains: needs a readable")
    assert "decisions.jsonl" in render_text(status)


def test_the_evals_phase_lists_taste_and_style_and_a_taste_review_comes_next():
    from personalised_agents.pipeline.snapshot import Snapshot
    from personalised_agents.pipeline.status import build_steps
    from tests.pipeline_fakes import snap
    from tests.test_taste_pool import make_pair
    import tempfile
    root = Path(tempfile.mkdtemp())
    config = make_config(root)
    pair = make_pair(1)
    s = snap(config, root, clusters=[object()], taste_pool=[pair], taste_pending=False,
             taste_verdicts={}, taste_open=[pair], taste_states={"length": "open"})
    phases = build_steps(s)
    evals = next(steps for phase_id, _, steps in phases if phase_id == "evals")
    assert [step.id for step in evals] == ["evalset", "taste", "style", "modal", "smoke", "baselines"]
    phases = [(p, t, [st for st in steps if st.id == "taste"]) for p, t, steps in phases if p == "evals"]
    assert find_next(phases, {}) == {"phase": "evals", "step": "taste", "kind": "review",
                                     "title": "Pick between answers", "summary": "0 picked · 1 to go at most",
                                     "why": "About fifty quick picks teach the model how you like to be answered.",
                                     "action": None, "tab": "taste", "hint": None}
