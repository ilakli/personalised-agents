import sys
from pathlib import Path

import personalised_agents.curate.cli as curate_cli
from personalised_agents.cli import build_parser, main


def test_curate_subcommand_is_registered():
    actions = [a for a in build_parser()._actions if a.dest == "command"]
    assert "curate" in actions[0].choices


def test_generate_token_is_long_and_urlsafe():
    token = curate_cli.generate_token()
    assert len(token) >= 40
    assert all(c.isalnum() or c in "-_" for c in token)


def test_parse_server_url():
    line = "curate server on http://127.0.0.1:53211/?token=abc-123\n"
    assert curate_cli.parse_server_url(line) == "http://127.0.0.1:53211/?token=abc-123"
    assert curate_cli.parse_server_url("some other output") is None


def test_needs_build_when_dist_missing(tmp_path):
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "main.tsx").write_text("x")
    assert curate_cli.needs_build(tmp_path)


def test_needs_build_when_source_newer(tmp_path):
    import os

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("built")
    src = tmp_path / "src"
    src.mkdir()
    newer = src / "main.tsx"
    newer.write_text("x")
    old = (dist / "index.html").stat().st_mtime - 100
    os.utime(dist / "index.html", (old, old))
    assert curate_cli.needs_build(tmp_path)


def test_fresh_build_is_not_rebuilt(tmp_path):
    import os

    src = tmp_path / "src"
    src.mkdir()
    (src / "main.tsx").write_text("x")
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("built")
    future = (src / "main.tsx").stat().st_mtime + 100
    os.utime(dist / "index.html", (future, future))
    assert not curate_cli.needs_build(tmp_path)


def test_missing_node_is_an_actionable_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: None)
    code = main(["curate", "--web-dir", str(tmp_path), "--no-browser"])
    assert code == 1
    err = capsys.readouterr().err
    assert "node" in err.lower() and "npm" in err.lower()


def test_run_spawns_server_and_opens_browser(monkeypatch, tmp_path, capsys):
    web = tmp_path / "web"
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("built")
    (web / "node_modules").mkdir()

    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    opened = []
    monkeypatch.setattr(curate_cli.webbrowser, "open", lambda url: opened.append(url))

    class FakeProc:
        def __init__(self):
            self.stdout = iter(["curate server on http://127.0.0.1:5000/?token=tok\n"])
            self.killed = False

        def wait(self):
            return 0

        def terminate(self):
            self.killed = True

        def poll(self):
            return None

    spawned = {}

    def fake_popen(cmd, **kwargs):
        spawned["cmd"] = cmd
        spawned["env"] = kwargs.get("env")
        return FakeProc()

    monkeypatch.setattr(curate_cli.subprocess, "Popen", fake_popen)

    code = main(["curate", "--web-dir", str(web), "--data-dir", str(tmp_path / "data")])
    assert code == 0
    assert "npm" in spawned["cmd"][0]
    assert spawned["env"]["CURATE_TOKEN"]
    assert spawned["env"]["PA_PYTHON"] == sys.executable
    assert spawned["env"]["PA_REPO_ROOT"] == str(Path.cwd())
    assert opened and opened[0].startswith("http://127.0.0.1:5000/?token=")


def test_no_browser_flag(monkeypatch, tmp_path):
    web = tmp_path / "web"
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("built")
    (web / "node_modules").mkdir()
    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    opened = []
    monkeypatch.setattr(curate_cli.webbrowser, "open", lambda url: opened.append(url))

    class FakeProc:
        stdout = iter(["curate server on http://127.0.0.1:5000/?token=tok\n"])

        def wait(self):
            return 0

        def terminate(self):
            pass

        def poll(self):
            return None

    monkeypatch.setattr(curate_cli.subprocess, "Popen", lambda *a, **k: FakeProc())
    code = main(["curate", "--web-dir", str(web), "--no-browser"])
    assert code == 0
    assert opened == []


def test_npm_install_failure_is_actionable(monkeypatch, tmp_path, capsys):
    import subprocess

    web = tmp_path / "web"
    web.mkdir()  # no node_modules -> npm install path is taken

    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(curate_cli.subprocess, "run", fake_run)

    code = main(["curate", "--web-dir", str(web), "--no-browser"])
    assert code == 1
    err = capsys.readouterr().err
    assert "npm install" in err
    assert "Traceback" not in err


def test_npm_build_failure_is_actionable(monkeypatch, tmp_path, capsys):
    import subprocess

    web = tmp_path / "web"
    (web / "node_modules").mkdir(parents=True)  # skip install, but no dist -> build path is taken

    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(curate_cli.subprocess, "run", fake_run)

    code = main(["curate", "--web-dir", str(web), "--no-browser"])
    assert code == 1
    err = capsys.readouterr().err
    assert "npm run build" in err
    assert "Traceback" not in err


def test_timeout_when_server_hangs(monkeypatch, tmp_path, capsys):
    import threading

    web = tmp_path / "web"
    (web / "dist").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("built")
    (web / "node_modules").mkdir()

    monkeypatch.setattr(curate_cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(curate_cli, "URL_TIMEOUT_SECONDS", 0.2)

    event = threading.Event()

    def blocking_stdout():
        yield "some output that doesn't match\n"
        event.wait()

    class FakeProc:
        def __init__(self):
            self.stdout = blocking_stdout()
            self.terminated = False

        def wait(self):
            return 0

        def terminate(self):
            self.terminated = True

        def poll(self):
            return None

    proc = FakeProc()
    monkeypatch.setattr(curate_cli.subprocess, "Popen", lambda *a, **k: proc)

    code = main(["curate", "--web-dir", str(web), "--no-browser"])
    assert code == 1
    assert proc.terminated
    err = capsys.readouterr().err
    assert "did not start within" in err
