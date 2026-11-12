import json
from types import SimpleNamespace

import pytest

import personalised_agents.taste.cli as taste_cli
from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.taste.pool import TastePaths, read_pool
from personalised_agents.taste.profile import read_profile
from tests.test_taste_prompts import LISTED, LONG, MID_A, MID_B, SHORT


class FakePairClient:
    def __init__(self):
        self.interrupt_wait = False
        self.submitted = []
        self._batches = {}

    def submit(self, requests):
        batch_id = f"batch-{len(self.submitted) + 1}"
        self.submitted.append(requests)
        self._batches[batch_id] = requests
        return batch_id

    def wait(self, batch_id):
        if self.interrupt_wait:
            self.interrupt_wait = False
            raise KeyboardInterrupt
        texts = {}
        for request in self._batches[batch_id]:
            custom_id = request["custom_id"]
            axis = custom_id.split("-")[0]
            first, second = {"length": (SHORT, LONG), "format": (MID_A, LISTED)}.get(axis, (MID_A, MID_B))
            texts[custom_id] = json.dumps({"question": f"Q {custom_id}?", "first": first, "second": second})
        return texts


@pytest.fixture
def env(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    write_clusters([Cluster(0, "Gardening", (), ("docs.example.com",), 1),
                    Cluster(1, "Cycling", (), ("docs.example.com",), 1)], corpus / "clusters.json")
    decisions = tmp_path / "decisions.jsonl"
    config = tmp_path / "config.yaml"
    config.write_text(
        "enrich:\n"
        f"  corpus_dir: {json.dumps(str(corpus))}\n"
        f"  decisions_path: {json.dumps(str(decisions))}\n"
        "taste:\n"
        f"  dir: {json.dumps(str(tmp_path / 'taste'))}\n"
        "  narrow_per_axis: 2\n  holdout_per_axis: 1\n  overgenerate: 1.0\n",
        encoding="utf-8",
    )
    fake = FakePairClient()
    monkeypatch.setattr(taste_cli, "make_batch_client", lambda config: fake)
    return SimpleNamespace(config=str(config), corpus=corpus, decisions=decisions, fake=fake,
                           paths=TastePaths(tmp_path / "taste"))


def test_build_writes_the_pool_after_confirming(env, capsys):
    assert main(["taste", "--config", env.config, "--build", "--yes"]) == 0
    pool = read_pool(env.paths.pool)
    assert len(pool) == 15 and sum(p.holdout for p in pool) == 0   # 3 per axis; 3 // 5 == 0 held out
    out = capsys.readouterr().out
    assert "Sends to Anthropic: the names of your interest areas" in out and "~$" in out
    assert "Pick between them: personalised-agents curate (taste tab)" in out
    assert pending_meta(env.paths.state, "pool") is None


def test_build_declined_sends_nothing(env, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert main(["taste", "--config", env.config, "--build"]) == 0
    assert env.fake.submitted == [] and not env.paths.pool.exists()
    assert "Nothing sent." in capsys.readouterr().out


def test_build_refuses_to_replace_picks_without_force(env, capsys):
    main(["taste", "--config", env.config, "--build", "--yes"])
    assert main(["taste", "--config", env.config, "--build", "--yes"]) == 1
    assert "--force" in capsys.readouterr().err
    assert main(["taste", "--config", env.config, "--build", "--force", "--yes"]) == 0


def test_build_resumes_an_interrupted_batch_without_paying_twice(env, capsys):
    env.fake.interrupt_wait = True
    assert main(["taste", "--config", env.config, "--build", "--yes"]) == 130
    assert "Re-run the same command" in capsys.readouterr().err
    assert main(["taste", "--config", env.config, "--build"]) == 0     # no prompt: nothing new to send
    assert len(env.fake.submitted) == 1 and env.paths.pool.exists()


def test_build_needs_clusters(env, capsys):
    (env.corpus / "clusters.json").unlink()
    assert main(["taste", "--config", env.config, "--build", "--yes"]) == 1
    assert "run enrich first" in capsys.readouterr().err


def test_profile_waits_for_the_picks_then_writes(env, capsys):
    assert main(["taste", "--config", env.config, "--profile"]) == 1          # no pairs
    main(["taste", "--config", env.config, "--build", "--yes"])
    assert main(["taste", "--config", env.config, "--profile"]) == 1          # 15 still to pick
    assert "15 pairs still to pick" in capsys.readouterr().err
    for pair in read_pool(env.paths.pool):
        append_decision(env.decisions, Decision(pair.pair_id, "taste", "a", "2026-11-12T10:00:00+00:00"))
    assert main(["taste", "--config", env.config, "--profile"]) == 0
    assert read_profile(env.paths.profile) is not None
    assert "style tab" in capsys.readouterr().out


def test_bare_taste_prints_where_things_stand(env, capsys):
    main(["taste", "--config", env.config, "--build", "--yes"])
    capsys.readouterr()
    assert main(["taste", "--config", env.config]) == 0
    out = capsys.readouterr().out
    assert "length" in out and "15 pairs still to pick" in out


def _damage_pool(env):
    env.paths.pool.parent.mkdir(parents=True, exist_ok=True)
    env.paths.pool.write_text("{not json\n", encoding="utf-8")


def test_force_rebuilds_a_damaged_pool(env):
    _damage_pool(env)
    assert main(["taste", "--config", env.config, "--build", "--force", "--yes"]) == 0
    assert len(read_pool(env.paths.pool)) == 15


@pytest.mark.parametrize("extra", [[], ["--profile"], ["--build", "--yes"]])
def test_damaged_pool_is_one_line_not_a_traceback(env, capsys, extra):
    _damage_pool(env)
    assert main(["taste", "--config", env.config, *extra]) == 1
    assert (f"{env.paths.pool} is unreadable; taste --build --force rewrites it."
            in capsys.readouterr().err)
