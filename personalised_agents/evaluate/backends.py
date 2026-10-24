"""Where answers come from. Generator is the seam: the runner hands it one
arm's chunk of requests and gets texts back. ModalGenerator (open-weight
arms) and OpenAIGenerator (gpt) are the only classes here that reach a
network, and no test constructs either against a real service."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from personalised_agents.config import EvaluateConfig, MissingSecretError, require_env
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.evaluate.store import load_state, save_state
from personalised_agents.evaluate.vllm_side import ADAPTER_VOLUME, lora_rank_slot

MODAL_SETUP_HINT = (
    "Modal is not set up: run `modal token new` (or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)."
)


@dataclass(frozen=True)
class GenRequest:
    key: str
    messages: tuple[dict, ...]
    seed: int
    adapter: bool

    def to_dict(self) -> dict:
        return {"key": self.key, "messages": list(self.messages), "seed": self.seed}


@dataclass(frozen=True)
class GenResult:
    key: str
    text: str
    truncated: bool
    error: str | None = None


class Generator(Protocol):
    def generate(self, requests: list[GenRequest]) -> list[GenResult]: ...


def modal_configured(environ: Mapping[str, str] | None = None, home: Path | None = None) -> bool:
    """Whether a Modal token is available, checked without importing modal:
    MODAL_TOKEN_ID/MODAL_TOKEN_SECRET, else the config file (MODAL_CONFIG_PATH
    or ~/.modal.toml)."""
    env = os.environ if environ is None else environ
    if env.get("MODAL_TOKEN_ID") and env.get("MODAL_TOKEN_SECRET"):
        return True
    configured = env.get("MODAL_CONFIG_PATH")
    path = Path(configured) if configured else (home or Path.home()) / ".modal.toml"
    return path.is_file()


def leftover_adapter(state_path: str | Path) -> str | None:
    """The adapter a run recorded as uploaded to Modal and not yet deleted."""
    return load_state(state_path).get("modal_adapter")


def removal_command(name: str) -> str:
    return f"modal volume rm {ADAPTER_VOLUME} /{name} -r"


class AdapterUploads:
    """The fine-tuned adapter's stay on Modal: uploaded to the adapters Volume
    for one run, deleted at its end. The remote name is saved in state.json
    before the upload starts, so a run that dies part-way leaves a record the
    next run uses to delete the leftover."""

    def __init__(
        self,
        volume: Any,
        state_path: Path,
        *,
        not_found: tuple[type[BaseException], ...] = (FileNotFoundError,),
        out: Callable[[str], None] = print,
    ) -> None:
        self.volume = volume
        self.state_path = Path(state_path)
        self.not_found = not_found
        self.out = out

    def _record(self, name: str | None) -> None:
        state = load_state(self.state_path)
        if name is None:
            state.pop("modal_adapter", None)
        else:
            state["modal_adapter"] = name
        save_state(self.state_path, state)

    def clear_leftover(self) -> None:
        name = load_state(self.state_path).get("modal_adapter")
        if name:
            self.out(f"Deleting an adapter an interrupted run left on Modal ({name}) ...")
            self.remove(name)

    def upload(self, adapter: AdapterInfo) -> str:
        name = f"{adapter.run_id}-{adapter.sha256[:12]}"
        self._record(name)
        with self.volume.batch_upload(force=True) as batch:
            batch.put_directory(str(adapter.path), f"/{name}")
        return name

    def remove(self, name: str) -> bool:
        try:
            self.volume.remove_file(f"/{name}", recursive=True)
        except self.not_found:
            pass
        except Exception as error:  # noqa: BLE001 — recorded; the next run retries
            self.out(f"Could not delete the adapter from Modal ({error}); the next `evaluate` "
                     f"retries, or delete it yourself: {removal_command(name)}")
            return False
        self._record(None)
        return True


def clear_modal_leftover(
    state_path: str | Path,
    *,
    volume_factory: Callable[[], Any] | None = None,
    out: Callable[[str], None] = print,
) -> None:
    """Delete an adapter an earlier run left on Modal. Runs at the start of
    every `evaluate` and `--smoke`, whether or not they need a GPU, and opens
    no app: only the Volume is touched."""
    name = leftover_adapter(state_path)
    if not name:
        return
    not_found: tuple[type[BaseException], ...] = (FileNotFoundError,)
    if volume_factory is None:
        if not modal_configured():
            out(f"An adapter from an earlier run is still on Modal ({name}). Set up Modal and "
                f"re-run, or delete it yourself: {removal_command(name)}")
            return
        import modal

        not_found = (FileNotFoundError, modal.exception.NotFoundError)

        def volume_factory():
            return modal.Volume.from_name(ADAPTER_VOLUME)

    AdapterUploads(volume_factory(), Path(state_path), not_found=not_found, out=out).clear_leftover()


class ModalGenerator:
    """One ephemeral Modal app for the length of a run (a context manager):
    nothing is left deployed, and the adapter is deleted from the Volume on
    exit. Checks Modal's token at construction, before any cost."""

    def __init__(
        self,
        config: EvaluateConfig,
        adapter: AdapterInfo | None,
        *,
        state_path: Path,
        lora_rank: int,
        out: Callable[[str], None] = print,
    ) -> None:
        if not modal_configured():
            raise MissingSecretError(MODAL_SETUP_HINT)
        self.config = config
        self.adapter = adapter
        self.state_path = Path(state_path)
        self.lora_rank = lora_rank
        self.out = out
        self._stack = ExitStack()
        self._uploads: AdapterUploads | None = None
        self._remote: str | None = None
        self._engine: Any = None

    def __enter__(self) -> "ModalGenerator":
        import modal

        from personalised_agents.evaluate import modal_app

        try:
            self._stack.enter_context(modal.enable_output())
            self._stack.enter_context(modal_app.app.run())
        except modal.exception.AuthError as error:
            self._stack.close()
            raise MissingSecretError(MODAL_SETUP_HINT) from error
        try:
            self._uploads = AdapterUploads(
                modal_app.adapters, self.state_path,
                not_found=(FileNotFoundError, modal.exception.NotFoundError), out=self.out,
            )
            self._uploads.clear_leftover()
            if self.adapter is not None:
                stuck = leftover_adapter(self.state_path)
                if stuck:
                    # Uploading now would overwrite its record and orphan it.
                    raise RuntimeError(
                        f"an earlier adapter is still on Modal ({stuck}) and could not be "
                        f"deleted; delete it with `{removal_command(stuck)}` and re-run"
                    )
                self.out("Uploading the adapter to Modal for this run ...")
                self._remote = self._uploads.upload(self.adapter)
            engine = modal_app.Engine.with_options(gpu=self.config.modal_gpu)
            self._engine = engine(
                hf_repo=self.config.hf_repo,
                hf_revision=self.config.hf_revision,
                max_lora_rank=lora_rank_slot(self.lora_rank),
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        wants_adapter = any(r.adapter for r in requests)
        if wants_adapter and self._remote is None:
            raise RuntimeError("the fine-tuned arm needs an adapter, and none was uploaded")
        c = self.config
        settings = {
            "temperature": c.temperature, "top_p": c.top_p, "top_k": c.top_k,
            "min_p": c.min_p, "presence_penalty": c.presence_penalty, "max_tokens": c.max_tokens,
        }
        raw = self._engine.generate.remote(
            [r.to_dict() for r in requests], settings, self._remote if wants_adapter else None
        )
        return [GenResult(item["key"], item["text"], item["truncated"]) for item in raw]

    def __exit__(self, *exc_info) -> None:
        try:
            if self._uploads is not None:
                # Also covers an upload that died part-way: its name is recorded.
                name = self._remote or leftover_adapter(self.state_path)
                if name:
                    self._uploads.remove(name)
                self._remote = None
        finally:
            self._stack.close()


class OpenAIGenerator:
    """The gpt arm: the Responses API with the model's default reasoning
    settings — the answer ChatGPT would give. One failed request becomes an
    error result, retried by the next run; the rest of the chunk stands."""

    def __init__(self, model: str, max_output_tokens: int, *, workers: int = 8, sdk: Any = None) -> None:
        if sdk is None:
            require_env("OPENAI_API_KEY")
            import openai

            sdk = openai.OpenAI()
        self.sdk = sdk
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.workers = workers

    def _one(self, request: GenRequest) -> GenResult:
        try:
            response = self.sdk.responses.create(
                model=self.model,
                input=list(request.messages),
                max_output_tokens=self.max_output_tokens,
                store=False,  # keep the questions out of OpenAI's retained responses
            )
        except Exception as error:  # noqa: BLE001 — one failed answer is retried next run
            return GenResult(request.key, "", False, error=str(error))
        text = getattr(response, "output_text", "") or ""
        return GenResult(request.key, text, getattr(response, "status", None) == "incomplete")

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            return list(pool.map(self._one, requests))
