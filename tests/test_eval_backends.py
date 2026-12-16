import py_compile
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from personalised_agents.config import EvaluateConfig, MissingSecretError
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.evaluate.backends import (
    AdapterUploads,
    GenRequest,
    GenResult,
    ModalGenerator,
    OpenAIGenerator,
    clear_modal_leftover,
    leftover_adapter,
    modal_configured,
)
from personalised_agents.evaluate.store import load_state, save_state
from personalised_agents.evaluate.vllm_side import (
    lora_rank_slot,
    needs_remap,
    remap_lora_key,
    result_record,
    sampling_kwargs,
)

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "personalised_agents"


# -- vllm_side ---------------------------------------------------------------

@pytest.mark.parametrize("key, expected", [
    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
     "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"),
    ("base_model.model.model.language_model.layers.3.mlp.up_proj.lora_B.weight",
     "base_model.model.model.language_model.layers.3.mlp.up_proj.lora_B.weight"),
    ("base_model.model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_A.weight"),
])
def test_remap_lora_key(key, expected):
    assert remap_lora_key(key) == expected


def test_needs_remap():
    assert needs_remap(["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"])
    assert not needs_remap(["base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight"])


@pytest.mark.parametrize("rank, slot", [(1, 8), (8, 8), (16, 16), (17, 32), (512, 512)])
def test_lora_rank_slot(rank, slot):
    assert lora_rank_slot(rank) == slot


def test_lora_rank_slot_refuses_ranks_vllm_cannot_serve():
    with pytest.raises(ValueError):
        lora_rank_slot(600)


def test_sampling_kwargs_and_result_record():
    settings = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5, "max_tokens": 1024}
    assert sampling_kwargs(settings, 42) == {**settings, "seed": 42}
    assert result_record("k", "t", "length") == {"key": "k", "text": "t", "truncated": True}
    assert result_record("k", "t", "stop")["truncated"] is False


def test_modal_app_compiles_and_only_backends_import_it():
    py_compile.compile(str(PACKAGE / "evaluate" / "modal_app.py"), doraise=True)
    for path in PACKAGE.rglob("*.py"):
        if path.name in ("modal_app.py", "backends.py", "modal_serve.py", "modal_backend.py"):
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(import|from)\s+[\w.]*modal_app\b", text), path
        assert not re.search(r"^\s*(import modal\b|from modal\b)", text, re.MULTILINE), path


# -- Modal setup -------------------------------------------------------------

def test_modal_configured_by_env_tokens(tmp_path):
    assert modal_configured({"MODAL_TOKEN_ID": "a", "MODAL_TOKEN_SECRET": "b"}, home=tmp_path)
    assert not modal_configured({"MODAL_TOKEN_ID": "a"}, home=tmp_path)


def test_modal_configured_by_config_file(tmp_path):
    assert not modal_configured({}, home=tmp_path)
    (tmp_path / ".modal.toml").write_text("[default]\n")
    assert modal_configured({}, home=tmp_path)
    custom = tmp_path / "custom.toml"
    assert not modal_configured({"MODAL_CONFIG_PATH": str(custom)}, home=tmp_path)
    custom.write_text("")
    assert modal_configured({"MODAL_CONFIG_PATH": str(custom)}, home=tmp_path)


def test_modal_generator_refuses_without_a_token(monkeypatch, tmp_path):
    monkeypatch.setattr("personalised_agents.evaluate.backends.modal_configured", lambda: False)
    with pytest.raises(MissingSecretError, match="modal token new"):
        ModalGenerator(EvaluateConfig(), None, state_path=tmp_path / "state.json", lora_rank=16)


# -- adapter uploads ---------------------------------------------------------

class FakeVolume:
    def __init__(self, *, fail_upload=False, fail_remove=False, missing=False, missing_error=KeyError):
        self.files = {}
        self.removed = []
        self.fail_upload = fail_upload
        self.fail_remove = fail_remove
        self.missing = missing
        self.missing_error = missing_error

    def batch_upload(self, force=False):
        volume = self

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_directory(self, local, remote):
                if volume.fail_upload:
                    raise ConnectionError("upload dropped")
                volume.files[remote] = sorted(p.name for p in Path(local).iterdir())

        return Batch()

    def remove_file(self, path, recursive=False):
        if self.fail_remove:
            raise ConnectionError("network down")
        if self.missing:
            raise self.missing_error(path)
        self.removed.append(path)


def adapter(tmp_path):
    directory = tmp_path / "adapter"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}")
    (directory / "adapter_model.safetensors").write_bytes(b"w")
    return AdapterInfo("run-1", directory, "abcdef0123456789" * 4)


def test_upload_and_remove(tmp_path):
    state = tmp_path / "state.json"
    volume = FakeVolume()
    uploads = AdapterUploads(volume, state, out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert name == "run-1-abcdef012345"
    assert volume.files["/run-1-abcdef012345"] == ["adapter_config.json", "adapter_model.safetensors"]
    assert load_state(state)["modal_adapter"] == name
    assert uploads.remove(name) is True
    assert volume.removed == ["/run-1-abcdef012345"]
    assert "modal_adapter" not in load_state(state)


def test_an_interrupted_upload_is_deleted_by_the_next_run(tmp_path):
    state = tmp_path / "state.json"
    with pytest.raises(ConnectionError):
        AdapterUploads(FakeVolume(fail_upload=True), state, out=lambda line: None).upload(adapter(tmp_path))
    assert load_state(state)["modal_adapter"] == "run-1-abcdef012345"
    volume = FakeVolume()
    lines = []
    AdapterUploads(volume, state, out=lines.append).clear_leftover()
    assert volume.removed == ["/run-1-abcdef012345"]
    assert "modal_adapter" not in load_state(state)
    assert "interrupted run" in lines[0]


def test_a_failed_removal_keeps_the_record(tmp_path):
    state = tmp_path / "state.json"
    uploads = AdapterUploads(FakeVolume(fail_remove=True), state, out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert uploads.remove(name) is False
    assert load_state(state)["modal_adapter"] == name


def test_an_already_missing_adapter_counts_as_removed(tmp_path):
    state = tmp_path / "state.json"
    uploads = AdapterUploads(FakeVolume(missing=True), state, not_found=(KeyError,), out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert uploads.remove(name) is True
    assert "modal_adapter" not in load_state(state)


# -- OpenAI ------------------------------------------------------------------

class FakeResponses:
    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies[kwargs["input"][-1]["content"]]
        if isinstance(reply, Exception):
            raise reply
        return reply


def request(key, prompt):
    return GenRequest(key, ({"role": "user", "content": prompt},), 1, False)


def test_openai_generator_uses_the_responses_api_and_keeps_order():
    responses = FakeResponses({
        "Q1": SimpleNamespace(output_text="A1", status="completed"),
        "Q2": SimpleNamespace(output_text="", status="incomplete"),
        "Q3": RuntimeError("rate limited"),
    })
    generator = OpenAIGenerator("gpt-6.1-sol", 25000, workers=2, sdk=SimpleNamespace(responses=responses))
    results = generator.generate([request("i1|gpt", "Q1"), request("i2|gpt", "Q2"), request("i3|gpt", "Q3")])
    assert results == [
        GenResult("i1|gpt", "A1", False),
        GenResult("i2|gpt", "", True),
        GenResult("i3|gpt", "", False, error="rate limited"),
    ]
    assert {c["input"][-1]["content"] for c in responses.calls} == {"Q1", "Q2", "Q3"}
    assert all(c["model"] == "gpt-6.1-sol" and c["max_output_tokens"] == 25000 for c in responses.calls)


def test_openai_generator_requires_the_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingSecretError):
        OpenAIGenerator("gpt-6.1-sol", 10)


def test_gen_request_to_dict():
    assert request("k", "Q").to_dict() == {"key": "k", "messages": [{"role": "user", "content": "Q"}], "seed": 1}


def test_modal_image_uses_the_native_sampler():
    # FlashInfer's sampler JIT-compiles a CUDA kernel at warmup and needs nvcc,
    # which the slim image lacks: vLLM failed with "Could not find nvcc".
    source = (PACKAGE / "evaluate" / "modal_app.py").read_text(encoding="utf-8")
    assert '"VLLM_USE_FLASHINFER_SAMPLER": "0"' in source


def test_modal_app_keeps_runtime_annotations():
    # modal.parameter() reads its type from the runtime annotation; postponed
    # (string) annotations make Modal fail at import with "No class parameter
    # encoder implemented for type".
    source = (PACKAGE / "evaluate" / "modal_app.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in source


def test_modals_file_not_found_counts_as_removed_by_default(tmp_path):
    # modal 1.6's Volume.remove_file re-raises NotFoundError as FileNotFoundError.
    state = tmp_path / "state.json"
    uploads = AdapterUploads(FakeVolume(missing=True, missing_error=FileNotFoundError), state,
                             out=lambda line: None)
    name = uploads.upload(adapter(tmp_path))
    assert uploads.remove(name) is True
    assert leftover_adapter(state) is None


def test_clear_modal_leftover_deletes_without_an_app(tmp_path):
    state = tmp_path / "state.json"
    save_state(state, {"modal_adapter": "run-1-abc"})
    volume = FakeVolume()
    clear_modal_leftover(state, volume_factory=lambda: volume, out=lambda line: None)
    assert volume.removed == ["/run-1-abc"]
    assert leftover_adapter(state) is None


def test_clear_modal_leftover_without_modal_gives_the_manual_command(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    save_state(state, {"modal_adapter": "run-1-abc"})
    monkeypatch.setattr("personalised_agents.evaluate.backends.modal_configured", lambda: False)
    lines = []
    clear_modal_leftover(state, out=lines.append)
    assert "modal volume rm personalised-agents-adapters /run-1-abc -r" in lines[0]
    assert leftover_adapter(state) == "run-1-abc"


def test_clear_modal_leftover_with_nothing_recorded_does_nothing(tmp_path):
    def no_volume():
        raise AssertionError("no volume needed")

    clear_modal_leftover(tmp_path / "state.json", volume_factory=no_volume)


# -- ModalGenerator lifecycle, against stand-in modal / modal_app modules ----

@pytest.fixture
def fake_modal(monkeypatch):
    volume = FakeVolume()
    calls = SimpleNamespace(remote=[], app_closed=0, with_options=[],
                            fail_engine=False, fail_generate=False)

    class Remote:
        def remote(self, requests, settings, adapter):
            calls.remote.append(adapter)
            if calls.fail_generate:
                raise RuntimeError("container crashed")
            return [{"key": r["key"], "text": "t", "truncated": False} for r in requests]

    class EngineInstance:
        generate = Remote()

    class Engine:
        @staticmethod
        def with_options(gpu):
            calls.with_options.append(gpu)
            if calls.fail_engine:
                raise RuntimeError("bad gpu")
            return lambda **params: EngineInstance()

    @contextmanager
    def run():
        try:
            yield
        finally:
            calls.app_closed += 1

    @contextmanager
    def enable_output():
        yield

    class AuthError(Exception):
        pass

    class NotFoundError(Exception):
        pass

    modal = SimpleNamespace(enable_output=enable_output,
                            exception=SimpleNamespace(AuthError=AuthError, NotFoundError=NotFoundError))
    app_module = SimpleNamespace(app=SimpleNamespace(run=run), adapters=volume, Engine=Engine)
    import personalised_agents.evaluate as package

    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "personalised_agents.evaluate.modal_app", app_module)
    monkeypatch.setattr(package, "modal_app", app_module, raising=False)
    monkeypatch.setattr("personalised_agents.evaluate.backends.modal_configured", lambda: True)
    return SimpleNamespace(volume=volume, calls=calls)


def modal_generator(tmp_path, info):
    return ModalGenerator(EvaluateConfig(), info, state_path=tmp_path / "state.json",
                          lora_rank=16, out=lambda line: None)


FINETUNED = GenRequest("i|finetuned", ({"role": "user", "content": "Q"},), 1, True)
NAME = "/run-1-abcdef012345"


def test_modal_generator_uploads_the_adapter_and_deletes_it_on_exit(fake_modal, tmp_path):
    with modal_generator(tmp_path, adapter(tmp_path)) as generator:
        assert NAME in fake_modal.volume.files
        assert generator.generate([FINETUNED]) == [GenResult("i|finetuned", "t", False)]
    assert fake_modal.calls.remote == ["run-1-abcdef012345"]
    assert fake_modal.calls.with_options == ["A100-80GB"]
    assert fake_modal.volume.removed == [NAME]
    assert leftover_adapter(tmp_path / "state.json") is None
    assert fake_modal.calls.app_closed == 1


def test_modal_generator_deletes_the_adapter_when_generation_fails(fake_modal, tmp_path):
    fake_modal.calls.fail_generate = True
    with pytest.raises(RuntimeError, match="container crashed"):
        with modal_generator(tmp_path, adapter(tmp_path)) as generator:
            generator.generate([FINETUNED])
    assert fake_modal.volume.removed == [NAME]


def test_modal_generator_deletes_the_adapter_when_setup_fails_after_upload(fake_modal, tmp_path):
    fake_modal.calls.fail_engine = True
    with pytest.raises(RuntimeError, match="bad gpu"):
        with modal_generator(tmp_path, adapter(tmp_path)):
            pass
    assert fake_modal.volume.removed == [NAME]
    assert fake_modal.calls.app_closed == 1


def test_modal_generator_deletes_a_half_uploaded_adapter(fake_modal, tmp_path):
    fake_modal.volume.fail_upload = True
    with pytest.raises(ConnectionError):
        with modal_generator(tmp_path, adapter(tmp_path)):
            pass
    assert fake_modal.volume.removed == [NAME]
    assert leftover_adapter(tmp_path / "state.json") is None


def test_modal_generator_clears_an_earlier_leftover_on_enter(fake_modal, tmp_path):
    save_state(tmp_path / "state.json", {"modal_adapter": "old-run"})
    with modal_generator(tmp_path, None):
        pass
    assert fake_modal.volume.removed == ["/old-run"]


def test_openai_answers_are_not_stored_by_openai():
    responses = FakeResponses({"Q1": SimpleNamespace(output_text="A1", status="completed")})
    OpenAIGenerator("m", 10, sdk=SimpleNamespace(responses=responses)).generate([request("k", "Q1")])
    assert responses.calls[0]["store"] is False


def test_an_undeletable_leftover_blocks_a_new_upload(fake_modal, tmp_path):
    # Uploading would overwrite the leftover's record and orphan it on Modal.
    save_state(tmp_path / "state.json", {"modal_adapter": "old-run"})
    fake_modal.volume.fail_remove = True
    with pytest.raises(RuntimeError, match="modal volume rm personalised-agents-adapters /old-run -r"):
        with modal_generator(tmp_path, adapter(tmp_path)):
            pass
    assert fake_modal.volume.files == {}
    assert leftover_adapter(tmp_path / "state.json") == "old-run"
