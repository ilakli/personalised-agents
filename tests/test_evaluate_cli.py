import json
import os
from types import SimpleNamespace

import pytest

import personalised_agents.evaluate.cli as evaluate_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError, load_config
from personalised_agents.evaluate.evalset import load_evalset
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.evaluate.planning import load_context, plan_run
from personalised_agents.taste.profile import StyleProfile, write_profile
from personalised_agents.evaluate.store import EvalPaths, load_state, read_records, save_state
from tests.eval_fakes import FakeBatchClient, FakeGenerator, page, write_corpus


def quoted(path):
    return json.dumps(str(path))


def cluster_pages(cid, n=10):
    return [page(f"https://docs.example.com/c{cid}/{i}", f"Topic{cid}x{i} notes",
                 f"Notes on word{cid}y{i} and term{cid}z{i}.") for i in range(n)]


def write_config(env, corpus, decisions, holdout="0.5", judge_mode="claude"):
    env.config.write_text(
        "enrich:\n"
        f"  corpus_dir: {quoted(corpus)}\n"
        f"  decisions_path: {quoted(decisions)}\n"
        "synthesize:\n"
        f"  holdout_fraction: {holdout}\n"
        "taste:\n"
        f"  dir: {quoted(env.tmp / 'taste')}\n"
        "train:\n"
        f"  models_path: {quoted(env.tmp / 'models.json')}\n"
        f"  models_dir: {quoted(env.tmp / 'models')}\n"
        "evaluate:\n"
        f"  eval_dir: {quoted(env.eval)}\n"
        f"  judge_mode: {judge_mode}\n"
        "  draft_advice: 2\n"
        "  draft_decision: 2\n"
        "  draft_honesty: 2\n"
        "  draft_restraint: 2\n"
        "  min_per_family: 1\n"
        "  batch_poll_seconds: 0\n"
        "  chunk_size: 4\n",
        encoding="utf-8",
    )


def corpus(root, global_narrative="Settling into a first garden."):
    return write_corpus(
        root,
        clusters={cid: cluster_pages(cid) for cid in (0, 1, 2)},
        labels={0: "Gardening", 1: "Cycling", 2: "Typography"},
        narratives={0: "Grows tomatoes.", 1: "Commutes by bike.", 2: "Likes serif fonts."},
        global_narrative=global_narrative,
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    ns = SimpleNamespace(
        tmp=tmp_path, config=tmp_path / "config.yaml", eval=tmp_path / "eval",
        batch=FakeBatchClient(), vllm=FakeGenerator("vllm"), gpt=FakeGenerator("gpt"),
        factories=[], cleared=[],
    )
    corpus_dir, decisions = corpus(tmp_path)
    ns.corpus, ns.decisions = corpus_dir, decisions
    write_config(ns, corpus_dir, decisions)

    def vllm_factory(config, adapter):
        ns.factories.append(("vllm", adapter))
        return ns.vllm

    def gpt_factory(config):
        ns.factories.append(("gpt", None))
        return ns.gpt

    monkeypatch.setattr(evaluate_cli, "make_batch_client", lambda config: ns.batch)
    monkeypatch.setattr(evaluate_cli, "make_vllm_generator", vllm_factory)
    monkeypatch.setattr(evaluate_cli, "make_gpt_generator", gpt_factory)
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: True)
    monkeypatch.setattr(evaluate_cli, "clear_modal_leftover",
                        lambda state_path, **kwargs: ns.cleared.append(state_path), raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return ns


def evaluate(env, *extra):
    return main(["evaluate", "--config", str(env.config), *extra])


def build_and_freeze(env):
    assert evaluate(env, "--build", "--yes") == 0
    assert evaluate(env, "--freeze") == 0


def answered_arms(env):
    return {r["arm"] for r in read_records(env.eval / "answers.jsonl")}


def add_adapter(env, *, train_prompt=None):
    run_dir = env.tmp / "models" / "run-1"
    adapter = run_dir / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    if train_prompt is not None:
        row = {"messages": [{"role": "user", "content": train_prompt},
                            {"role": "assistant", "content": "a"}]}
        (run_dir / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (env.tmp / "models.json").write_text(json.dumps({"current": "run-1", "runs": [{
        "run_id": "run-1", "identity": "i", "created_at": "2026-10-20T00:00:00Z",
        "base_model": "Qwen/Qwen3.5-4B", "hyperparams": {}, "dataset": {}, "estimate": {},
        "phase": "done", "adapter_path": str(adapter), "adapter_verified": True,
    }]}))


# -- build -------------------------------------------------------------------

def test_build_writes_the_draft_and_manifest(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert evaluate(env, "--build") == 0
    draft = (env.eval / "draft.yaml").read_text(encoding="utf-8")
    assert "Question for advice-00?" in draft
    manifest = json.loads((env.eval / "draft.manifest.json").read_text())
    assert len(manifest["items"]) == 8
    assert len(env.batch.submitted) == 1
    assert load_state(env.eval / "state.json").get("batches", {}) == {}
    out = capsys.readouterr().out
    assert "Sends to Anthropic" in out and "evaluate --freeze" in out


@pytest.mark.parametrize("reply", ["n", EOFError])
def test_declining_the_draft_sends_nothing(env, monkeypatch, reply):
    def answer(prompt):
        if reply is EOFError:
            raise EOFError
        return reply

    monkeypatch.setattr("builtins.input", answer)
    assert evaluate(env, "--build") == 0
    assert env.batch.submitted == []
    assert not (env.eval / "draft.yaml").exists()


def test_build_refuses_without_a_global_narrative(env, capsys):
    other, decisions = corpus(env.tmp / "other", global_narrative=None)
    write_config(env, other, decisions)
    assert evaluate(env, "--build", "--yes") == 1
    assert "global narrative" in capsys.readouterr().err
    assert env.batch.submitted == []


def test_build_refuses_to_overwrite_the_draft_without_force(env, capsys):
    assert evaluate(env, "--build", "--yes") == 0
    assert evaluate(env, "--build", "--yes") == 1
    assert "--force" in capsys.readouterr().err
    assert evaluate(env, "--build", "--yes", "--force") == 0
    assert len(env.batch.submitted) == 2


def test_an_interrupted_build_reattaches_instead_of_resubmitting(env):
    env.batch.interrupt_wait = True
    assert evaluate(env, "--build", "--yes") == 130
    assert "build" in load_state(env.eval / "state.json")["batches"]
    assert evaluate(env, "--build", "--yes") == 0
    assert len(env.batch.submitted) == 1
    assert (env.eval / "draft.yaml").exists()


def test_missing_anthropic_key_fails_before_anything(env, monkeypatch, capsys):
    def boom(config):
        raise MissingSecretError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(evaluate_cli, "make_batch_client", boom)
    assert evaluate(env, "--build", "--yes") == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


# -- freeze ------------------------------------------------------------------

def test_freeze_after_build(env, capsys):
    build_and_freeze(env)
    frozen = json.loads((env.eval / "evalset.json").read_text())
    assert len(frozen["items"]) == 8
    assert "Frozen 8 items (advice 2, decision 2, honesty 2, restraint 2)" in capsys.readouterr().out


def test_freeze_lists_problems(env, capsys):
    assert evaluate(env, "--build", "--yes") == 0
    draft = env.eval / "draft.yaml"
    text = draft.read_text(encoding="utf-8")
    draft.write_text(text.replace("- id: advice-00", "- id: advice-99", 1), encoding="utf-8")
    assert evaluate(env, "--freeze") == 1
    assert "advice-99: id is not in the draft manifest" in capsys.readouterr().err
    assert not (env.eval / "evalset.json").exists()


def test_freeze_refuses_to_overwrite_without_force(env, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--freeze") == 1
    assert "--force" in capsys.readouterr().err
    assert evaluate(env, "--freeze", "--force") == 0


def test_freeze_without_a_draft(env, capsys):
    assert evaluate(env, "--freeze") == 1
    assert "evaluate --build" in capsys.readouterr().err


# -- run ---------------------------------------------------------------------

def test_run_without_an_evalset_explains(env, capsys):
    assert evaluate(env, "--yes") == 1
    assert "evaluate --freeze" in capsys.readouterr().err


def test_run_refuses_a_moved_holdout_split(env, capsys):
    build_and_freeze(env)
    write_config(env, env.corpus, env.decisions, holdout="0.25")
    assert evaluate(env, "--yes") == 1
    assert "split has moved" in capsys.readouterr().err
    assert env.vllm.calls == []


def test_modal_not_configured_fails_before_any_cost(env, monkeypatch, capsys):
    build_and_freeze(env)
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: False)
    assert evaluate(env, "--yes") == 1
    assert "modal token new" in capsys.readouterr().err
    assert env.vllm.calls == [] and len(env.batch.submitted) == 1


def test_declining_the_run_sends_nothing(env, monkeypatch, capsys):
    build_and_freeze(env)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert evaluate(env) == 0
    assert env.vllm.calls == [] and len(env.batch.submitted) == 1
    out = capsys.readouterr().out
    assert "Nothing sent." in out
    assert "Anthropic: questions, ground truth, answers and your profile and narratives (the judge's background)" in out


def test_a_full_baseline_run_then_nothing_new(env, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0
    out = capsys.readouterr().out
    assert "Skipping the gpt arm: OPENAI_API_KEY is not set." in out
    assert "Skipping the finetuned arm: no trained model yet" in out
    assert answered_arms(env) == {"base", "cheatsheet"}
    assert len(read_records(env.eval / "answers.jsonl")) == 16
    assert env.vllm.entered == 1 and env.vllm.exited == 1
    judgments = read_records(env.eval / "judgments.jsonl")
    assert sum(r["kind"] == "battle" for r in judgments) == 16
    assert sum(r["kind"] == "confabulation" for r in judgments) == 4
    assert sum(r["kind"] == "restraint" for r in judgments) == 4
    report = (env.eval / "report.md").read_text(encoding="utf-8")
    assert "## Leaderboard" in report and "Pre-training check: WARNING" in report
    assert evaluate(env, "--yes") == 0
    assert "Nothing new to generate or judge." in capsys.readouterr().out
    assert len(env.batch.submitted) == 2


def test_the_gpt_arm_runs_with_a_key(env, monkeypatch):
    build_and_freeze(env)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert evaluate(env, "--yes") == 0
    assert answered_arms(env) == {"base", "cheatsheet", "gpt"}
    assert ("gpt", None) in env.factories


def test_an_interrupted_judge_batch_is_collected_next_run(env):
    build_and_freeze(env)
    env.batch.interrupt_wait = True
    assert evaluate(env, "--yes") == 130
    calls = len(env.vllm.calls)
    assert evaluate(env, "--yes") == 0
    assert len(env.vllm.calls) == calls  # nothing regenerated
    assert len(env.batch.submitted) == 2  # the judge batch was collected, not resent
    assert sum(r["kind"] == "battle" for r in read_records(env.eval / "judgments.jsonl")) == 16


def test_the_finetuned_arm_and_the_contamination_guard(env, capsys):
    build_and_freeze(env)
    first_prompt = json.loads((env.eval / "evalset.json").read_text())["items"][0]["prompt"]
    add_adapter(env, train_prompt=first_prompt)
    assert evaluate(env, "--yes") == 0
    out = capsys.readouterr().out
    assert "1 question(s) closely match a training question" in out
    [(kind, adapter)] = env.factories
    assert kind == "vllm" and adapter.run_id == "run-1"
    assert answered_arms(env) == {"base", "finetuned", "cheatsheet"}
    battles = [r for r in read_records(env.eval / "judgments.jsonl") if r["kind"] == "battle"]
    assert not any(r["item"] == "advice-00" and "finetuned" in (r["first"]["arm"], r["second"]["arm"])
                   for r in battles)
    assert any("finetuned" in (r["first"]["arm"], r["second"]["arm"]) for r in battles)


def test_report_makes_no_calls(env, monkeypatch, capsys):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0

    def forbidden(*args):
        raise AssertionError("--report must not call out")

    for name in ("make_batch_client", "make_vllm_generator", "make_gpt_generator"):
        monkeypatch.setattr(evaluate_cli, name, forbidden)
    capsys.readouterr()
    assert evaluate(env, "--report") == 0
    assert "Report:" in capsys.readouterr().out


def test_a_held_lock_refuses(env, capsys):
    env.eval.mkdir(parents=True, exist_ok=True)
    (env.eval / ".lock").write_text(str(os.getpid()))
    assert evaluate(env, "--report") == 1
    assert "another evaluate process" in capsys.readouterr().err


# -- smoke -------------------------------------------------------------------

def test_smoke_passes_on_the_base_model(env, capsys):
    assert evaluate(env, "--smoke", "--yes") == 0
    assert "Smoke test passed." in capsys.readouterr().out
    assert env.factories == [("vllm", None)]


def test_smoke_checks_the_adapter_changes_answers(env, capsys):
    add_adapter(env)
    assert evaluate(env, "--smoke", "--yes") == 0
    assert env.factories[0][1].run_id == "run-1"


def test_smoke_fails_when_the_adapter_changes_nothing(env, capsys):
    add_adapter(env)
    env.vllm = FakeGenerator("vllm", ignore_adapter=True)
    assert evaluate(env, "--smoke", "--yes") == 1
    assert "changed nothing" in capsys.readouterr().err


def test_smoke_without_modal(env, monkeypatch, capsys):
    monkeypatch.setattr(evaluate_cli, "modal_configured", lambda: False)
    assert evaluate(env, "--smoke", "--yes") == 1
    assert "modal token new" in capsys.readouterr().err


# -- review fixes ------------------------------------------------------------

def test_every_run_clears_a_leftover_adapter_even_without_modal_work(env):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0
    env.cleared.clear()
    assert evaluate(env, "--yes") == 0  # nothing new: no Modal app is opened
    assert env.cleared == [env.eval / "state.json"]
    assert evaluate(env, "--smoke", "--yes") == 0
    assert len(env.cleared) == 2


def test_report_warns_about_a_leftover_adapter(env, capsys):
    build_and_freeze(env)
    save_state(env.eval / "state.json", {"modal_adapter": "run-1-abc"})
    capsys.readouterr()
    assert evaluate(env, "--report") == 0
    assert "modal volume rm personalised-agents-adapters /run-1-abc -r" in capsys.readouterr().out


def test_collecting_an_interrupted_judge_batch_does_not_ask_to_pay_again(env, monkeypatch, capsys):
    build_and_freeze(env)
    env.batch.interrupt_wait = True
    assert evaluate(env, "--yes") == 130

    def no_prompt(question):
        raise AssertionError("asked to pay for an already-paid batch")

    monkeypatch.setattr("builtins.input", no_prompt)
    capsys.readouterr()
    assert evaluate(env) == 0
    assert "already paid for" in capsys.readouterr().out
    assert len(env.batch.submitted) == 2
    assert sum(r["kind"] == "battle" for r in read_records(env.eval / "judgments.jsonl")) == 16


def test_smoke_asks_before_sending(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda question: "n")
    assert evaluate(env, "--smoke") == 0
    assert env.factories == []
    assert "Nothing sent." in capsys.readouterr().out


def test_freeze_with_a_corrupt_manifest_explains(env, capsys):
    assert evaluate(env, "--build", "--yes") == 0
    (env.eval / "draft.manifest.json").write_text("{not json")
    assert evaluate(env, "--freeze") == 1
    assert "draft.manifest.json is unreadable" in capsys.readouterr().err


# -- planning and smoke records ------------------------------------------------

def test_plan_run_counts_what_a_run_would_do(env):
    build_and_freeze(env)
    config = load_config(env.config)
    paths = EvalPaths(env.eval)
    evalset = load_evalset(paths.evalset)
    run = plan_run(config, paths, evalset, gpt_available=False)
    assert set(run.plan) == {"base", "cheatsheet"}
    assert (run.vllm_count, run.gpt_count) == (16, 0)
    assert run.ctx.skipped["gpt"] == "OPENAI_API_KEY is not set"
    assert (len(run.battles), len(run.checks)) == (16, 8)
    assert run.has_work and run.estimate.total > 0
    cheatsheet = next(arm for arm in run.ctx.arms if arm.name == "cheatsheet")
    assert run.ctx.background and run.ctx.background in cheatsheet.system
    assert evaluate(env, "--yes") == 0
    assert not plan_run(config, paths, evalset, gpt_available=False).has_work
    judge_batch = env.batch.submitted[-1]
    assert run.ctx.background in judge_batch[0]["params"]["system"][0]["text"]


def test_the_cheatsheet_arm_is_told_the_reviewed_style_and_the_judge_is_not(env):
    build_and_freeze(env)
    profile = StyleProfile("style-1", {"length": "short"}, "- Keep answers short.")
    write_profile(profile, env.tmp / "taste" / "profile.json")
    append_decision(env.decisions, Decision("style-1", "style", "keep", "2026-11-01T00:00:00+00:00"))
    config = load_config(env.config)
    ctx = load_context(config, load_evalset(EvalPaths(env.eval).evalset))
    assert ctx.style.axes == {"length": "short"}
    cheatsheet = next(arm for arm in ctx.arms if arm.name == "cheatsheet")
    assert profile.text in cheatsheet.system
    assert profile.text not in ctx.background and "How they like answers" not in ctx.background


def test_without_a_reviewed_style_the_context_has_none(env):
    build_and_freeze(env)
    ctx = load_context(load_config(env.config), load_evalset(EvalPaths(env.eval).evalset))
    assert ctx.style is None
    cheatsheet = next(arm for arm in ctx.arms if arm.name == "cheatsheet")
    assert "How they like answers" not in cheatsheet.system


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


def test_an_eval_set_with_old_families_is_refused_cleanly(env, capsys):
    from personalised_agents.evaluate.evalset import evalset_hash, write_evalset

    payload = {"version": 1, "frozen_at": "2026-10-25T00:00:00Z", "global_narrative": "g",
               "holdout_fraction": 0.5,
               "items": [{"id": "interest-00", "family": "interest", "prompt": "Q?",
                          "sources": [], "clusters": []}]}
    payload["sha256"] = evalset_hash(payload)
    write_evalset(payload, env.eval / "evalset.json")
    assert evaluate(env, "--yes") == 1
    err = capsys.readouterr().err
    assert "old question families (interest)" in err and "evaluate --build --force" in err
    assert evaluate(env, "--report") == 1
    assert env.batch.submitted == []


# -- style checks ----------------------------------------------------------------

def review_style(env, axes):
    write_profile(StyleProfile("style-1", axes, "- Be blunt."), env.tmp / "taste" / "profile.json")
    append_decision(env.decisions, Decision("style-1", "style", "keep", "2026-11-01T00:00:00+00:00"))


def style_submissions(env):
    return [b for b in env.batch.submitted if b[0]["custom_id"].startswith("s-")]


def test_evaluate_scores_style_and_writes_the_records(env, capsys):
    build_and_freeze(env)
    review_style(env, {"tone": "blunt", "length": "short"})
    assert evaluate(env, "--yes") == 0
    paths = EvalPaths(env.eval)
    records = read_records(paths.style)
    assert records and all(r["kind"] == "style" and r["axis"] == "tone" for r in records)
    assert len(records) == 16
    assert "style checks" in capsys.readouterr().out
    config = load_config(env.config)
    run = plan_run(config, paths, load_evalset(paths.evalset), gpt_available=False)
    assert run.style_checks == []


def test_evaluate_without_a_profile_plans_no_style_checks(env):
    build_and_freeze(env)
    assert evaluate(env, "--yes") == 0
    assert not EvalPaths(env.eval).style.exists()
    assert style_submissions(env) == []


def test_an_interrupted_style_batch_is_collected_not_resent(env):
    build_and_freeze(env)
    review_style(env, {"tone": "blunt"})
    assert evaluate(env, "--yes") == 0  # answers and judging done; style done too
    paths = EvalPaths(env.eval)
    paths.style.unlink()
    state = load_state(paths.state)
    state.get("batches", {}).pop("style", None)
    save_state(paths.state, state)
    env.batch.submitted.clear()
    env.batch.interrupt_wait = True
    assert evaluate(env, "--yes") == 130
    assert len(style_submissions(env)) == 1
    assert evaluate(env, "--yes") == 0
    assert len(style_submissions(env)) == 1
    assert len(read_records(paths.style)) == 16


def test_a_stored_blank_answer_is_not_phantom_style_work(env):
    build_and_freeze(env)
    review_style(env, {"tone": "blunt"})
    assert evaluate(env, "--yes") == 0
    paths = EvalPaths(env.eval)
    first = read_records(paths.answers)[0]
    blank = {**first, "text": ""}
    with paths.answers.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(blank) + "\n")
    kept = [r for r in read_records(paths.style)
            if (r["item"], r["arm"]) != (first["item"], first["arm"])]
    paths.style.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    run = plan_run(load_config(env.config), paths, load_evalset(paths.evalset), gpt_available=False)
    assert run.style_checks == []
    assert not run.has_work


def test_a_damaged_pool_costs_only_the_profile_check_line(env, capsys):
    build_and_freeze(env)
    review_style(env, {"tone": "blunt"})
    pool = env.tmp / "taste" / "pool.jsonl"
    pool.write_text("{not json\n", encoding="utf-8")
    assert evaluate(env, "--yes") == 0
    report = (env.eval / "report.md").read_text(encoding="utf-8")
    assert f"Profile check: {pool} is unreadable." in report


def test_human_judge_mode_skips_claude_judging_and_reports_arena(env, capsys):
    write_config(env, env.corpus, env.decisions, judge_mode="human")
    build_and_freeze(env)
    env.batch.submitted.clear()
    assert evaluate(env, "--yes") == 0
    # Zero Anthropic batches submitted during evaluate when judge_mode is human (no style reviewed).
    assert env.batch.submitted == []
    assert not (env.eval / "judgments.jsonl").exists()
    report = (env.eval / "report.md").read_text(encoding="utf-8")
    assert "## Blind Human Arena" in report
    assert "blind human arena" in report
    assert "## Leaderboard" not in report
    out = capsys.readouterr().out
    assert "Blind human arena" in out


def test_claude_judge_flag_opts_into_automated_judging(env):
    write_config(env, env.corpus, env.decisions, judge_mode="human")
    build_and_freeze(env)
    env.batch.submitted.clear()
    assert evaluate(env, "--yes", "--claude-judge") == 0
    assert len(env.batch.submitted) == 1
    assert (env.eval / "judgments.jsonl").exists()
    report = (env.eval / "report.md").read_text(encoding="utf-8")
    assert "## Leaderboard" in report
