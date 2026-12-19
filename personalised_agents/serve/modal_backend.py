"""Modal Volume seam for `serve`: the only serve module besides modal_serve.py
that imports modal (mirrors evaluate/backends.py)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from personalised_agents.serve.config_gen import DEPLOY_VOLUME


def upload_to_modal_volume(manifest: dict, adapter_path: Path) -> None:
    import modal

    vol = modal.Volume.from_name(DEPLOY_VOLUME, create_if_missing=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        manifest_file = Path(tmpdir) / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(manifest_file), "/manifest.json")
            batch.put_directory(str(adapter_path), "/adapter")


def delete_from_modal_volume() -> None:
    import modal

    vol = modal.Volume.from_name(DEPLOY_VOLUME, create_if_missing=False)
    for remote in ("/adapter", "/manifest.json"):
        try:
            vol.remove_file(remote, recursive=True)
        except Exception:  # noqa: BLE001
            pass


def lookup_modal_endpoint_url(app_name: str, function_name: str = "openai_server") -> str | None:
    import modal

    try:
        url = modal.Function.from_name(app_name, function_name).get_web_url()
        return url.rstrip("/") if url else None
    except Exception:  # noqa: BLE001
        return None
