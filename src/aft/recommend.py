"""Hardware detection and QLoRA parameter recommendation."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from aft.config import LORA_ALPHA_MULTIPLIER, ModelInfo, Recommendation
from aft.errors import AftError


@dataclass(frozen=True)
class GpuInfo:
    """One CUDA device visible to torch."""

    name: str
    vram_mib: int


@dataclass(frozen=True)
class HardwareInfo:
    """Detected training hardware."""

    gpus: list[GpuInfo]
    total_vram_mib: int
    ram_mib: int | None
    bf16_supported: bool


def detect_hardware() -> HardwareInfo:
    """Detect CUDA devices, system RAM, and BF16 support."""
    import torch

    gpus: list[GpuInfo] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)
            gpus.append(GpuInfo(name=name, vram_mib=int(mem)))
    bf16 = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
    return HardwareInfo(
        gpus=gpus,
        total_vram_mib=sum(g.vram_mib for g in gpus),
        ram_mib=detect_system_ram_mib(),
        bf16_supported=bf16,
    )


def detect_system_ram_mib() -> int | None:
    """Detect total system RAM in MiB from /proc/meminfo.

    Returns ``None`` when detection fails (non-Linux, permissions, corrupt
    content). Callers must handle ``None`` explicitly — returning ``0`` would
    silently disable RAM-based feasibility checks.
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb // 1024
    except (OSError, ValueError):
        pass
    return None


#: Bytes per parameter for the dtype names safetensors reports.
_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
    "BOOL": 1,
}


def checkpoint_size_gib(params: float, dtype_bytes: int) -> float:
    """Estimate checkpoint size in GiB from parameter count and dtype.

    Shared by :func:`recommend` and
    :func:`aft.pipeline._warn_if_merge_wont_fit` so both use the same math.
    """
    return params * dtype_bytes / 1024**3


def _config_get(config: Mapping[str, Any], key: str) -> Any:
    """Read ``key`` from a HF config, falling back to a nested ``text_config``.

    Multimodal models (e.g. ``*ForConditionalGeneration``) put the language
    model hyper-parameters under ``text_config`` rather than at the top level.
    """
    if key in config and config[key] is not None:
        return config[key]
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        return None
    return text_config.get(key)


def _checkpoint_dtype_bytes(parameters: Mapping[str, int], total: int) -> int:
    """Mean bytes per parameter from the safetensors dtype histogram."""
    if not parameters:
        raise AftError("Safetensors metadata has no per-dtype parameter counts.")
    unknown = sorted(set(parameters) - set(_DTYPE_BYTES))
    if unknown:
        raise AftError(f"Unsupported safetensors dtype(s): {', '.join(unknown)}.")
    total_bytes = sum(
        count * _DTYPE_BYTES[dtype] for dtype, count in parameters.items()
    )
    return max(1, round(total_bytes / total))


def fetch_model_info(repo_id: str, token: str | None = None) -> ModelInfo:
    """Fetch model metadata from HuggingFace Hub.

    Uses the HF API to retrieve parameter count and architecture info,
    including hybrid ``layer_types`` and MoE expert counts, both of which
    determine whether this pipeline can handle the model at all.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.model_info(repo_id)

    safetensors = info.safetensors
    if safetensors is None or not safetensors.total:
        raise AftError(
            f"Model {repo_id} has no safetensors metadata, so its parameter"
            " count and checkpoint dtype cannot be determined."
        )
    config = info.config
    if config is None:
        raise AftError(f"Model {repo_id} has no config metadata.")

    raw_architectures = config.get("architectures")
    architectures: list[str] = (
        [] if raw_architectures is None else cast(list[str], raw_architectures)
    )
    raw_layer_types = cast(list[str] | None, _config_get(config, "layer_types"))
    layer_types = list(dict.fromkeys(raw_layer_types)) if raw_layer_types else []
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise AftError(f"Model {repo_id} config has no model_type.")

    return ModelInfo(
        repo_id=repo_id,
        params_b=safetensors.total / 1e9,
        model_type=model_type,
        architectures=architectures,
        hidden_size=cast(int | None, _config_get(config, "hidden_size")),
        num_layers=cast(int | None, _config_get(config, "num_hidden_layers")),
        layer_types=layer_types,
        num_experts=cast(int | None, _config_get(config, "num_experts")),
        dtype_bytes=_checkpoint_dtype_bytes(safetensors.parameters, safetensors.total),
        revision=info.sha,
    )


#: Data-driven size tiers: (max_params_b, lora_rank, lr, epochs, label).
_TIERS: list[tuple[float, int, float, int, str]] = [
    (3, 8, 2e-4, 3, "Small model (<3B)"),
    (8, 16, 2e-4, 2, "Medium model (3-8B)"),
    (20, 32, 1e-4, 2, "Large model (8-20B)"),
    (70, 64, 5e-5, 1, "Very large model (20-70B)"),
    (math.inf, 64, 2e-5, 1, "Massive model (>70B)"),
]


def _architecture_reasoning(
    model_info: ModelInfo, ram_mib: int | None, ram_gib: float
) -> list[str]:
    """Warnings about checkpoint size, MoE, hybrid attention, multimodal."""
    reasoning: list[str] = []
    checkpoint_gib = checkpoint_size_gib(
        model_info.params_b * 1e9, model_info.dtype_bytes
    )
    reasoning.append(
        f"Checkpoint ≈ {checkpoint_gib:.0f} GiB"
        f" ({model_info.dtype_bytes} bytes/param);"
        f" a CPU-side merge needs at least that much system RAM"
    )
    if ram_mib is None:
        reasoning.append(
            "⚠ Could not detect system RAM — merge feasibility cannot be assessed"
        )
    elif checkpoint_gib > ram_gib:
        reasoning.append(
            f"⚠ Checkpoint ({checkpoint_gib:.0f} GiB) exceeds system RAM"
            f" ({ram_gib:.0f} GiB) — the merge phase will not fit"
        )
    if model_info.num_experts:
        reasoning.append(
            f"⚠ Sparse MoE ({model_info.num_experts} experts):"
            f" total-parameter heuristics below are unreliable, and expert"
            f" layers must be verified as quantized"
        )
    if len(model_info.layer_types) > 1:
        reasoning.append(
            f"⚠ Hybrid attention (layer_types: "
            f"{', '.join(model_info.layer_types)}):"
            f" non-Linear modules will not match the default LoRA/GPTQ"
            f" targets"
        )
    if any(
        arch.endswith("ForConditionalGeneration") for arch in model_info.architectures
    ):
        reasoning.append(
            "⚠ Multimodal architecture — requires a processor-aware"
            " loader, not AutoModelForCausalLM"
        )
    return reasoning


def _size_tier(params_b: float) -> tuple[int, float, int, str]:
    """Pick (lora_rank, lr, epochs, label) from the data-driven tiers."""
    for max_params, lora_rank, lr, epochs, label in _TIERS[:-1]:
        if params_b < max_params:
            return lora_rank, lr, epochs, label
    _, lora_rank, lr, epochs, label = _TIERS[-1]
    return lora_rank, lr, epochs, label


def _seq_len_batch(
    remaining_gib: float,
    vram_gib: float,
    ram_gib: float,
    gpu_vram_mib: list[int] | None,
) -> tuple[int, int, dict[str, str] | None, str]:
    """Tune seq_len/batch/max_memory for the remaining VRAM budget.

    Returns ``(max_seq_len, batch_size, max_memory, reason)``.
    """
    if remaining_gib < 1.0:
        max_memory: dict[str, str] = {}
        if gpu_vram_mib:
            for i, vram in enumerate(gpu_vram_mib):
                max_memory[str(i)] = f"{int(vram / 1024 * 0.9)}GiB"
        else:
            max_memory["0"] = f"{int(vram_gib * 0.9)}GiB"
        max_memory["cpu"] = f"{int(ram_gib * 0.8)}GiB"
        return (
            512,
            1,
            max_memory,
            (
                f"VRAM very tight ({remaining_gib:.1f} GiB after weights) - "
                f"seq_len=512, batch=1, CPU offload enabled"
            ),
        )
    if remaining_gib < 4.0:
        return (
            1024,
            1,
            None,
            (f"VRAM tight ({remaining_gib:.1f} GiB remaining) → seq_len=1024, batch=1"),
        )
    if remaining_gib < 10.0:
        return (
            2048,
            1,
            None,
            (
                f"VRAM moderate ({remaining_gib:.1f} GiB remaining) → "
                f"seq_len=2048, batch=1"
            ),
        )
    return (
        2048,
        2,
        None,
        (
            f"VRAM comfortable ({remaining_gib:.1f} GiB remaining) → "
            f"seq_len=2048, batch=2"
        ),
    )


def recommend(
    model_info: ModelInfo,
    vram_mib: int,
    ram_mib: int | None,
    bf16_supported: bool,
    gpu_vram_mib: list[int] | None = None,
) -> Recommendation:
    """Compute recommended QLoRA SFT parameters for the given hardware.

    Args:
        model_info: Model metadata from :func:`fetch_model_info`.
        vram_mib: Total GPU VRAM in MiB.
        ram_mib: Total system RAM in MiB, or ``None`` if undetectable.
        bf16_supported: Whether the GPU supports BF16.
        gpu_vram_mib: Per-GPU VRAM list in MiB. When provided,
            ``max_memory`` will set per-device limits for each GPU.

    Returns:
        A :class:`Recommendation` with hyper-parameters and reasoning.
    """
    reasoning: list[str] = []
    params_b = model_info.params_b
    vram_gib = vram_mib / 1024
    ram_gib = ram_mib / 1024 if ram_mib is not None else 0

    reasoning.append(f"Model ~{params_b:.1f}B params on {vram_gib:.1f} GiB VRAM")
    reasoning.extend(_architecture_reasoning(model_info, ram_mib, ram_gib))

    if gpu_vram_mib and len(gpu_vram_mib) > 1:
        reasoning.append(
            f"Multi-GPU: {len(gpu_vram_mib)} GPUs"
            f" ({', '.join(f'{v / 1024:.0f} GiB' for v in gpu_vram_mib)})"
            f" → model shards via device_map='auto'"
        )

    lora_rank, lr, epochs, label = _size_tier(params_b)
    epoch_word = "epoch" if epochs == 1 else "epochs"
    reasoning.append(f"{label} → rank {lora_rank}, lr {lr}, {epochs} {epoch_word}")

    base_weights_gib = params_b * 0.55
    reasoning.append(f"QLoRA 4-bit base weights ≈ {base_weights_gib:.1f} GiB")

    remaining_gib = vram_gib * 0.85 - base_weights_gib - 2.0
    max_seq_len, batch_size, max_memory, mem_reason = _seq_len_batch(
        remaining_gib, vram_gib, ram_gib, gpu_vram_mib
    )
    reasoning.append(mem_reason)

    grad_accum = max(1, 16 // batch_size)
    reasoning.append(
        f"Effective batch size: {batch_size} × {grad_accum} = "
        f"{batch_size * grad_accum} (target ~16)"
    )

    if bf16_supported:
        reasoning.append("BF16 supported ✓ — will use bf16 compute")

    return Recommendation(
        lora_rank=lora_rank,
        lora_alpha=lora_rank * LORA_ALPHA_MULTIPLIER,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        epochs=epochs,
        max_memory=max_memory,
        reasoning=reasoning,
    )
