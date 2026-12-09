"""Validation and serving metadata for quantization formats."""

from dataclasses import dataclass

import torch

from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.ui import console

_VALID_FORMATS: frozenset[str] = frozenset({"gptq", "w8a8", "fp8"})
_VALID_GROUP_SIZES = (-1, 32, 64, 128)


@dataclass(frozen=True)
class QuantSpec:
    """Human label and vLLM flag for one validated quantization config."""

    label: str
    vllm_arg: str


def validate_quant_config(config: QuantizeConfig) -> QuantSpec:
    """Validate format-specific settings and return serving metadata.

    Raises:
        AftError: On an unknown format, an unsupported GPTQ group size, or an
            out-of-range SmoothQuant strength.
    """
    if config.format not in _VALID_FORMATS:
        raise AftError(
            f"Unknown quantization format '{config.format}'.\n"
            f"  Valid options: {', '.join(sorted(_VALID_FORMATS))}"
        )

    if config.format == "w8a8":
        if not 0.0 <= config.smoothing_strength <= 1.0:
            raise AftError(
                f"SmoothQuant strength must be in [0, 1]; got"
                f" {config.smoothing_strength}."
            )
        return QuantSpec("W8A8 Int8 (SmoothQuant)", "compressed-tensors")

    if config.format == "fp8":
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if (major, minor) < (8, 9):
                console.print(
                    f"[yellow]⚠ This GPU is sm_{major}{minor}; FP8 kernels"
                    f" need sm_89+. The artifact can be written here but"
                    f" cannot be benchmarked or validated on this machine."
                    f" Prefer GPTQ Int4 for a portable artifact.[/yellow]"
                )
        return QuantSpec("FP8", "fp8")

    if config.group_size not in _VALID_GROUP_SIZES:
        raise AftError(
            f"Unsupported GPTQ group size {config.group_size}.\n"
            "  Valid options: 128 (recommended), 64, 32, or -1"
            " (per-column).\n"
            "  vLLM's gptq_marlin kernel expects 128 or -1."
        )
    return QuantSpec(f"GPTQ Int{config.bits}", "gptq_marlin")
