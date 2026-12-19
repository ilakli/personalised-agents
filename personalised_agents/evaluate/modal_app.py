"""The Modal side of the open-weight arms: one GPU container runs vLLM on the
pinned Qwen3.5-4B revision (text-only) and answers one arm's chunk of chat
requests per call, with the fine-tuned adapter switched on per call.
Imported only by backends.ModalGenerator, and by Modal inside the container.
No test imports it (tests compile it)."""

import shutil
from pathlib import Path

import modal

from personalised_agents.evaluate.vllm_side import (
    ADAPTER_VOLUME,
    HF_CACHE_VOLUME,
    MAX_MODEL_LEN,
    VLLM_VERSION,
    needs_remap,
    remap_lora_key,
    result_record,
    sampling_kwargs,
)

HF_CACHE = "/root/.cache/huggingface"
ADAPTERS = "/adapters"

hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True)
adapters = modal.Volume.from_name(ADAPTER_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    # The native sampler: FlashInfer's JIT-compiles a kernel and needs nvcc,
    # which this slim image does not have.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("personalised_agents")
)

app = modal.App("personalised-agents-evaluate", image=image)


@app.cls(gpu="L4", volumes={HF_CACHE: hf_cache, ADAPTERS: adapters}, timeout=60 * 60, scaledown_window=120)
class Engine:
    hf_repo: str = modal.parameter()
    hf_revision: str = modal.parameter()
    max_lora_rank: int = modal.parameter(default=16)

    @modal.enter()
    def load(self) -> None:
        from vllm import LLM

        self.llm = LLM(
            model=self.hf_repo,
            revision=self.hf_revision,
            language_model_only=True,
            enable_lora=True,
            max_lora_rank=self.max_lora_rank,
            max_model_len=MAX_MODEL_LEN,
            enforce_eager=True,
        )
        self.loras: dict[str, tuple[int, str]] = {}

    def _lora(self, name: str):
        from vllm.lora.request import LoRARequest

        if name not in self.loras:
            from safetensors.torch import load_file, save_file

            adapters.reload()
            target = Path("/tmp/adapters") / name
            shutil.rmtree(target, ignore_errors=True)
            shutil.copytree(Path(ADAPTERS) / name, target)
            weights = target / "adapter_model.safetensors"
            tensors = load_file(str(weights))
            if needs_remap(tensors):
                save_file({remap_lora_key(k): v for k, v in tensors.items()}, str(weights))
            self.loras[name] = (len(self.loras) + 1, str(target))
        lora_id, path = self.loras[name]
        return LoRARequest(name, lora_id, path)

    @modal.method()
    def generate(self, requests: list[dict], settings: dict, adapter: str | None) -> list[dict]:
        from vllm import SamplingParams

        outputs = self.llm.chat(
            [request["messages"] for request in requests],
            sampling_params=[SamplingParams(**sampling_kwargs(settings, r["seed"])) for r in requests],
            lora_request=self._lora(adapter) if adapter else None,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        return [
            result_record(request["key"], output.outputs[0].text, output.outputs[0].finish_reason)
            for request, output in zip(requests, outputs)
        ]
