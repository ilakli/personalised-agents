"""Optional macOS LaunchAgent helper so the local capture receiver can run at login."""

from __future__ import annotations

import xml.sax.saxutils as xml
from pathlib import Path

LABEL = "com.personalised-agents.capture"


def plist_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def render_plist(
    *,
    python_executable: str,
    repo_root: Path,
    port: int,
    log_dir: Path,
) -> str:
    esc = xml.escape
    repo_str = esc(str(repo_root.resolve()))
    py_str = esc(str(python_executable))
    out_log = esc(str((log_dir / "capture.out.log").resolve()))
    err_log = esc(str((log_dir / "capture.err.log").resolve()))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LABEL}</string>
  <key>WorkingDirectory</key>
  <string>{repo_str}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{py_str}</string>
    <string>-m</string>
    <string>personalised_agents.cli</string>
    <string>capture</string>
    <string>--serve</string>
    <string>--port</string>
    <string>{int(port)}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>{out_log}</string>
  <key>StandardErrorPath</key>
  <string>{err_log}</string>
</dict>
</plist>
"""


def install_launchd(
    *,
    python_executable: str,
    repo_root: Path,
    port: int,
    log_dir: Path,
    home: Path | None = None,
) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    target = plist_path(home)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_plist(
            python_executable=python_executable,
            repo_root=repo_root,
            port=port,
            log_dir=log_dir,
        ),
        encoding="utf-8",
    )
    return target


def uninstall_launchd(*, home: Path | None = None) -> bool:
    target = plist_path(home)
    if target.exists():
        target.unlink()
        return True
    return False
