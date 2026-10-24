import json

from personalised_agents.evaluate.batches import clear_batch, pending_meta, run_batch


class Client:
    def __init__(self, state_path):
        self.state_path = state_path
        self.submitted = []
        self.saved_before_wait = None

    def submit(self, requests):
        self.submitted.append(requests)
        return "msgbatch_9"

    def wait(self, batch_id):
        self.saved_before_wait = json.loads(self.state_path.read_text())
        return {"x": f"text from {batch_id}"}


def test_submits_and_saves_the_id_and_meta_before_waiting(tmp_path):
    state = tmp_path / "state.json"
    client = Client(state)
    texts, meta = run_batch(client, state, "judge", [{"custom_id": "x"}], {"x": {"kind": "battle"}},
                            out=lambda line: None)
    assert texts == {"x": "text from msgbatch_9"}
    assert meta == {"x": {"kind": "battle"}}
    assert client.saved_before_wait["batches"]["judge"] == {"id": "msgbatch_9", "meta": {"x": {"kind": "battle"}}}


def test_reattaches_to_a_pending_batch_without_submitting(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"batches": {"judge": {"id": "msgbatch_old", "meta": {"x": {"k": 1}}}}}))
    client = Client(state)
    lines = []
    texts, meta = run_batch(client, state, "judge", [{"custom_id": "new"}], {"new": {}}, out=lines.append)
    assert client.submitted == []
    assert texts == {"x": "text from msgbatch_old"}
    assert meta == {"x": {"k": 1}}
    assert "Reattaching" in lines[0]


def test_nothing_to_send_and_nothing_pending_returns_empty(tmp_path):
    state = tmp_path / "state.json"
    client = Client(state)
    assert run_batch(client, state, "judge", [], {}, out=lambda line: None) == ({}, {})
    assert client.submitted == []


def test_pending_meta_and_clear(tmp_path):
    state = tmp_path / "state.json"
    assert pending_meta(state, "build") is None
    run_batch(Client(state), state, "build", [{"custom_id": "x"}], {"x": {"id": "x"}}, out=lambda line: None)
    assert pending_meta(state, "build") == {"x": {"id": "x"}}
    clear_batch(state, "build")
    assert pending_meta(state, "build") is None
