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


def _warn_blackwell_int8() -> None:
    """Warn when quantizing W8A8 on a GPU that cannot serve it in vLLM."""
    # Blackwell (sm >= 100) can quantize but not serve INT8; skip the check
    # on ROCm, where device capability reports gfx, not sm.
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return
    major, minor = torch.cuda.get_device_capability()
    if major >= 10:
        console.print(
            f"[yellow]⚠ This GPU is sm_{major}{minor}; vLLM's INT8 kernels"
            f" serve Ampere/Ada/Hopper (and AMD Instinct via AITER), not"
            f" Blackwell. The artifact can be written here but cannot be"
            f" served on this machine. Prefer FP8 on Blackwell.[/yellow]"
        )


def _warn_fp8_below_sm89() -> None:
    """Warn when FP8 kernels are unavailable on this machine."""
    if not torch.cuda.is_available():
        return
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        console.print(
            f"[yellow]⚠ This GPU is sm_{major}{minor}; FP8 kernels need"
            f" sm_89+. The artifact can be written here but cannot be"
            f" benchmarked or validated on this machine. Prefer GPTQ Int4"
            f" for a portable artifact.[/yellow]"
        )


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

    if config.format in ("w8a8", "fp8") and config.bits != 8:
        raise AftError(f"{config.format.upper()} requires bits=8; got {config.bits}.")

    if config.format == "w8a8":
        if not 0.0 <= config.smoothing_strength <= 1.0:
            raise AftError(
                f"SmoothQuant strength must be in [0, 1]; got"
                f" {config.smoothing_strength}."
            )
        _warn_blackwell_int8()
        return QuantSpec("W8A8 Int8 (SmoothQuant)", "compressed-tensors")

    if config.format == "fp8":
        _warn_fp8_below_sm89()
        return QuantSpec("FP8", "fp8")

    if config.bits not in (2, 3, 4, 8):
        raise AftError(
            f"Unsupported GPTQ bit width {config.bits}.  Valid options: 2, 3, 4, or 8."
        )
    if config.group_size not in _VALID_GROUP_SIZES:
        raise AftError(
            f"Unsupported GPTQ group size {config.group_size}.\n"
            "  Valid options: 128 (recommended), 64, 32, or -1"
            " (per-column); vLLM's gptq_marlin kernel supports all four."
        )
    return QuantSpec(f"GPTQ Int{config.bits}", "gptq_marlin")
