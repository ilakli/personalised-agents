import json
import subprocess
from pathlib import Path

from personalised_agents.cli import main
from personalised_agents.config import Config
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.serve import cli as serve_cli
from personalised_agents.serve.config_gen import (
    build_deploy_manifest,
    ensure_serve_token,
    extract_modal_endpoint_url,
    render_client_guides,
)

REPO = Path(__file__).resolve().parents[1]


def test_modal_serve_module_compiles_cleanly():
    src = (REPO / "personalised_agents" / "serve" / "modal_serve.py").read_text(encoding="utf-8")
    compile(src, "modal_serve.py", "exec")


def test_ensure_serve_token_persists_across_calls(tmp_path):
    token_path = tmp_path / "serve_token"
    first = ensure_serve_token(token_path)
    assert first.startswith("pa_live_")
    assert ensure_serve_token(token_path) == first


def test_extract_modal_endpoint_url_and_render_guides(tmp_path):
    sample = (
        "✓ Created objects.\n"
        "├── 🔨 Created web function openai_server => "
        "https://alice--personalised-agents-serve-openai-server.modal.run\n"
    )
    url = extract_modal_endpoint_url(sample)
    assert url == "https://alice--personalised-agents-serve-openai-server.modal.run"

    guides = render_client_guides(url, model_name="personal", token_path=tmp_path / "serve_token", repo_root=tmp_path)
    assert f"{url}/v1" in guides
    assert "Goose" in guides
    assert "Jan" in guides
    assert "OpenClaw" in guides
    assert "pa_search_memory" in guides
    assert "pa_live_" not in guides  # never prints raw token unless requested


def test_build_deploy_manifest_matches_config_and_adapter(tmp_path):
    cfg = Config()
    adapter = AdapterInfo(run_id="run-42", path=tmp_path / "adapter", sha256="a" * 64)
    m = build_deploy_manifest(cfg, adapter, model_name="my-qwen", tool_call_parser="qwen3_xml")
    assert m["hf_repo"] == cfg.evaluate.hf_repo
    assert m["hf_revision"] == cfg.evaluate.hf_revision
    assert m["max_lora_rank"] == 16
    assert m["model_name"] == "my-qwen"
    assert m["tool_call_parser"] == "qwen3_xml"
    assert m["run_id"] == "run-42"


def test_serve_cli_deploy_status_and_teardown(tmp_path, monkeypatch, capsys):
    adapter_dir = tmp_path / "models" / "run-1" / "adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    models_json = tmp_path / "models.json"
    models_json.write_text(json.dumps({
        "current": "run-1",
        "runs": [{
            "run_id": "run-1", "identity": "id", "created_at": "2026-12-16T00:00:00Z",
            "base_model": "Qwen/Qwen3.8-27B", "hyperparams": {}, "dataset": {}, "estimate": {},
            "phase": "done", "adapter_path": str(adapter_dir), "adapter_verified": True,
        }],
    }), encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"train:\n  models_path: {json.dumps(str(models_json))}\n  models_dir: {json.dumps(str(tmp_path / 'models'))}\n",
        encoding="utf-8",
    )

    state_file = tmp_path / "serve.json"
    token_file = tmp_path / "serve_token"
    monkeypatch.setattr(serve_cli, "DEFAULT_SERVE_STATE", state_file)
    monkeypatch.setattr(serve_cli, "DEFAULT_SERVE_TOKEN", token_file)
    monkeypatch.setattr(serve_cli, "modal_configured", lambda: True)

    uploaded = []
    deleted = []
    cmds = []

    monkeypatch.setattr(serve_cli, "make_uploader", lambda: lambda m, p: uploaded.append((m, p)))
    monkeypatch.setattr(serve_cli, "make_deleter", lambda: lambda: deleted.append(True))
    monkeypatch.setattr(serve_cli, "make_url_lookup", lambda: lambda _app: None)

    def fake_runner(cmd, *, env=None):
        cmds.append((cmd, env))
        if "deploy" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout="=> https://demo--personalised-agents-serve-openai-server.modal.run\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(serve_cli, "make_cmd_runner", lambda: fake_runner)

    # Declining confirmation sends nothing
    monkeypatch.setattr("builtins.input", lambda _p: "n")
    assert main(["serve", "--config", str(cfg), "--deploy"]) == 0
    assert uploaded == [] and cmds == []

    # Deploying with --yes uploads, creates secret, deploys, saves serve.json
    assert main(["serve", "--config", str(cfg), "--deploy", "--yes"]) == 0
    assert len(uploaded) == 1
    assert len(cmds) == 2
    assert state_file.exists()
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["endpoint_url"] == "https://demo--personalised-agents-serve-openai-server.modal.run"

    # Status renders client snippets
    capsys.readouterr()
    assert main(["serve", "--config", str(cfg), "--status"]) == 0
    out = capsys.readouterr().out
    assert "https://demo--personalised-agents-serve-openai-server.modal.run/v1" in out

    # Teardown stops app, deletes volume files, removes local state
    assert main(["serve", "--config", str(cfg), "--teardown", "--yes"]) == 0
    assert deleted == [True]
    assert not state_file.exists()
