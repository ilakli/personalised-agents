import json
import os
from types import SimpleNamespace

import pytest

import personalised_agents.train.cli as train_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.train.runs import load_registry
from tests.train_fakes import FakeClient

ROWS = [
    {
        "messages": [
            {"role": "user", "content": f"question {i}?"},
            {"role": "assistant", "content": f"answer {i}. " * 20},
        ]
    }
    for i in range(40)
]


def quoted(path):
    return json.dumps(str(path))


@pytest.fixture
def env(tmp_path, monkeypatch):
    dataset = tmp_path / "sft_dataset.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in ROWS), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "enrich:\n"
        f"  decisions_path: {quoted(tmp_path / 'decisions.jsonl')}\n"
        "synthesize:\n"
        f"  dataset_path: {quoted(dataset)}\n"
        f"  candidates_path: {quoted(tmp_path / 'sft_candidates.jsonl')}\n"
        "taste:\n"
        f"  dir: {quoted(tmp_path / 'taste')}\n"
        "train:\n"
        f"  models_path: {quoted(tmp_path / 'models.json')}\n"
        f"  models_dir: {quoted(tmp_path / 'models')}\n"
        "  poll_seconds: 0\n",
        encoding="utf-8",
    )
    ns = SimpleNamespace(tmp=tmp_path, dataset=dataset, config=config, client=FakeClient())
    monkeypatch.setattr(train_cli, "make_client", lambda cfg: ns.client)
    return ns


def train(env, *extra):
    return main(["train", "--config", str(env.config), *extra])


def registry(env):
    return load_registry(env.tmp / "models.json")


def test_missing_key_fails_before_anything(env, monkeypatch, capsys):
    def boom(cfg):
        raise MissingSecretError("TOGETHER_API_KEY is not set.")

    monkeypatch.setattr(train_cli, "make_client", boom)
    assert train(env, "--yes") == 1
    assert "TOGETHER_API_KEY" in capsys.readouterr().err
    assert not (env.tmp / "models").exists()


def test_declining_the_prompt_uploads_nothing(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert train(env) == 0
    out = capsys.readouterr().out
    assert "Nothing uploaded." in out
    assert "38 train / 2 validation" in out
    assert "uploaded to Together AI; deleted after training" in out
    assert env.client.uploads == []
    assert registry(env).runs == []


def test_typed_yes_trains_end_to_end(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert train(env) == 0
    saved = registry(env)
    assert saved.runs[0].phase == "done"
    assert saved.current == saved.runs[0].run_id
    assert "Done. Adapter:" in capsys.readouterr().out


def test_yes_flag_skips_the_prompt(env, monkeypatch):
    def no_prompt(prompt):
        raise AssertionError("prompted despite --yes")

    monkeypatch.setattr("builtins.input", no_prompt)
    assert train(env, "--yes") == 0


def test_malformed_dataset_is_refused_before_any_upload(env, capsys):
    with env.dataset.open("a", encoding="utf-8") as handle:
        handle.write('{"messages": [{"role": "user", "content": "dangling"}]}\n')
    assert train(env, "--yes") == 1
    assert "line 41: the last message must be from the assistant" in capsys.readouterr().err
    assert env.client.uploads == []


def test_missing_dataset_is_refused(env, capsys):
    env.dataset.unlink()
    assert train(env, "--yes") == 1
    assert "run export first" in capsys.readouterr().err


def test_identical_finished_run_is_not_retrained_without_force(env, capsys):
    assert train(env, "--yes") == 0
    assert train(env, "--yes") == 0
    assert "already trained" in capsys.readouterr().out
    assert env.client.jobs_created == 1
    assert train(env, "--yes", "--force") == 0
    assert env.client.jobs_created == 2
    run_ids = [run.run_id for run in registry(env).runs]
    assert len(set(run_ids)) == 2


def test_stale_dataset_warns(env, capsys):
    decisions = env.tmp / "decisions.jsonl"
    decisions.write_text("{}\n", encoding="utf-8")
    later = env.dataset.stat().st_mtime + 10
    os.utime(decisions, (later, later))
    assert train(env, "--yes") == 0
    assert "newer than" in capsys.readouterr().err


def test_a_live_lock_refuses(env, capsys):
    (env.tmp / "models").mkdir()
    (env.tmp / "models" / ".train.lock").write_text(str(os.getpid()))
    assert train(env, "--yes") == 1
    assert f"pid {os.getpid()}" in capsys.readouterr().err
    assert env.client.uploads == []


def test_unreadable_registry_is_refused_and_untouched(env, capsys):
    path = env.tmp / "models.json"
    path.write_text("{oops", encoding="utf-8")
    assert train(env, "--yes") == 1
    assert path.read_text(encoding="utf-8") == "{oops"
    assert "will not overwrite" in capsys.readouterr().err
    assert env.client.uploads == []


def test_ctrl_c_detaches_and_a_rerun_reattaches(env, capsys):
    env.client = FakeClient(statuses=("running", "interrupt", "completed"))
    assert train(env, "--yes") == 130
    assert "Re-run `train` to continue" in capsys.readouterr().err
    assert registry(env).in_flight().phase == "training"
    assert train(env) == 0
    assert "Resuming run" in capsys.readouterr().out
    assert registry(env).runs[0].phase == "done"
    assert env.client.jobs_created == 1


def test_resuming_notes_a_changed_dataset(env, capsys):
    env.client = FakeClient(statuses=("running", "interrupt", "completed"))
    assert train(env, "--yes") == 130
    with env.dataset.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(ROWS[0]) + "\n")
    assert train(env) == 0
    assert "dataset has changed" in capsys.readouterr().out


def test_an_interrupted_upload_is_abandoned_then_retrained(env):
    env.client = FakeClient(interrupt_wait=True)
    assert train(env, "--yes") == 130
    env.client = FakeClient()
    assert train(env, "--yes") == 0
    runs = registry(env).runs
    assert [run.phase for run in runs] == ["failed", "done"]
    assert runs[0].error == "interrupted before launch"
    assert env.client.deleted[0] == ("file", "file-1")


def test_status_lists_runs_and_retries_pending_deletions(env, capsys):
    env.client = FakeClient(delete_failures={"ml-model": 2})
    assert train(env, "--yes") == 0
    capsys.readouterr()
    assert train(env, "--status") == 0
    assert "STILL ON TOGETHER: model ml-model" in capsys.readouterr().out
    assert train(env, "--status") == 0
    assert "STILL ON TOGETHER" not in capsys.readouterr().out


def test_status_with_no_runs(env, capsys):
    assert train(env, "--status") == 0
    assert "No training runs yet." in capsys.readouterr().out


def test_cancel_with_nothing_in_flight(env, capsys):
    assert train(env, "--cancel") == 0
    assert "nothing to cancel" in capsys.readouterr().out


def test_cancel_an_in_flight_run(env):
    env.client = FakeClient(statuses=("running", "interrupt", "running"))
    assert train(env, "--yes") == 130
    assert train(env, "--cancel") == 0
    assert registry(env).runs[0].phase == "cancelled"
    assert env.client.cancelled == ["ft-1"]


def test_losing_contact_exits_with_a_resume_hint(env, capsys):
    env.client = FakeClient(statuses=("running", "unreachable", "completed"))
    assert train(env, "--yes") == 1
    assert "Lost contact with Together" in capsys.readouterr().err
    assert registry(env).in_flight().phase == "training"


def test_a_refused_launch_exits_1_and_deletes_the_files(env, capsys):
    env.client = FakeClient(reject_launch="unsupported base model")
    assert train(env, "--yes") == 1
    assert "refused to launch" in capsys.readouterr().out
    assert env.client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert registry(env).runs[0].phase == "failed"


def test_an_interrupted_launch_reattaches_instead_of_relaunching(env, capsys):
    env.client = FakeClient(interrupt_launch=True)
    assert train(env, "--yes") == 130
    assert train(env, "--yes") == 0
    assert "reattaching" in capsys.readouterr().out
    assert env.client.jobs_created == 1
    assert [run.phase for run in registry(env).runs] == ["done"]


def test_status_lists_the_files_of_an_interrupted_upload(env, capsys):
    env.client = FakeClient(interrupt_wait=True)
    assert train(env, "--yes") == 130
    capsys.readouterr()
    assert train(env, "--status") == 0
    assert "STILL ON TOGETHER: file file-1" in capsys.readouterr().out


def test_cancel_escapes_a_stuck_download(env):
    env.client = FakeClient(download_failures=99)
    assert train(env, "--yes") == 1
    assert registry(env).in_flight().phase == "downloading"
    assert train(env, "--cancel") == 0
    assert registry(env).in_flight() is None
    assert ("model", "ml-model") in env.client.deleted


def test_cancel_with_keep_remote_keeps_a_stuck_downloads_model(env):
    env.client = FakeClient(download_failures=99)
    assert train(env, "--yes") == 1
    assert train(env, "--cancel", "--keep-remote") == 0
    assert registry(env).runs[0].phase == "cancelled"
    assert ("model", "ml-model") not in env.client.deleted
