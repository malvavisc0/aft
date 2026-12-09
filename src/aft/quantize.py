"""GPTQ / FP8 quantization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from aft.artifact import sanitize_saved_config, write_provenance
from aft.calibration import get_calibration_data
from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.model_loading import load_model_inputs, resolve_dtype
from aft.model_utils import copy_auxiliary_files
from aft.ui import console

_VALID_FORMATS = {"gptq", "fp8"}
_VALID_GROUP_SIZES = (-1, 32, 64, 128)


def report_layer_coverage(model: Any, *, strict: bool) -> None:
    """Report which linear layers GPTQ actually quantized.

    Relaxing ``layer_modules_strict`` lets GPTQModel skip modules it does not
    recognise — on hybrid architectures that silently leaves most layers in
    BF16.  Counting quantized versus quantizable modules turns that silent
    quality loss into a visible, actionable failure.
    """
    inner = getattr(model, "model", model)

    quantized: list[str] = []
    unquantized: list[str] = []
    for name, module in inner.named_modules():
        cls = type(module).__name__
        if "QuantLinear" in cls or hasattr(module, "qweight"):
            quantized.append(name)
        elif isinstance(module, torch.nn.Linear):
            unquantized.append(name)

    total = len(quantized) + len(unquantized)
    if total == 0:
        logger.warning("Found no linear modules to report coverage for")
        return

    pct = 100.0 * len(quantized) / total
    console.print(
        f"[cyan]Layer coverage: {len(quantized)}/{total} linear modules"
        f" quantized ({pct:.1f}%)[/cyan]"
    )
    if unquantized:
        preview = ", ".join(unquantized[:10])
        logger.warning(
            "{} linear modules were NOT quantized (e.g. {})",
            len(unquantized),
            preview,
        )
        if strict:
            raise AftError(
                f"{len(unquantized)} of {total} linear modules were"
                f" left unquantized:\n  {preview}\n"
                "  This usually means the architecture has module types\n"
                "  GPTQModel does not recognise (hybrid attention, MoE\n"
                "  experts, MTP heads). Verify support for this"
                " architecture,\n"
                "  or re-run with strict layer coverage disabled if"
                " leaving\n"
                "  these layers in full precision is intentional."
            )


def validate_quant_config(
    config: QuantizeConfig,
) -> tuple[bool, str, str]:
    """Validate format, group size, and FP8 capability.

    Returns ``(is_fp8, quant_label, vllm_quant_arg)``.
    """
    if config.format not in _VALID_FORMATS:
        raise AftError(
            f"Unknown quantization format '{config.format}'.\n"
            f"  Valid options: {', '.join(sorted(_VALID_FORMATS))}"
        )

    is_fp8 = config.format == "fp8"
    quant_label = "FP8" if is_fp8 else f"GPTQ Int{config.bits}"
    vllm_quant_arg = "fp8" if is_fp8 else "gptq_marlin"

    if not is_fp8 and config.group_size not in _VALID_GROUP_SIZES:
        raise AftError(
            f"Unsupported GPTQ group size {config.group_size}.\n"
            "  Valid options: 128 (recommended), 64, 32, or -1"
            " (per-column).\n"
            "  vLLM's gptq_marlin kernel expects 128 or -1."
        )

    if is_fp8 and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            console.print(
                f"[yellow]⚠ This GPU is sm_{major}{minor}; FP8 kernels"
                f" need sm_89+. The artifact can be written here but"
                f" cannot be benchmarked or validated on this machine."
                f" Prefer GPTQ Int4 for a portable artifact.[/yellow]"
            )

    return is_fp8, quant_label, vllm_quant_arg


def load_model_for_quantization(
    model_path: Path,
    config: QuantizeConfig,
    *,
    is_fp8: bool,
    hf_token: str | None,
) -> tuple[Any, Any, Any, list[dict[str, Any]]]:
    """Load config, processor, calibration data, and the GPTQModel.

    Returns ``(model, processor, hf_config, calibration)``.
    """
    from gptqmodel import GPTQModel
    from gptqmodel import QuantizeConfig as GptqCfg
    from gptqmodel.quantization import FORMAT

    hf_config, multimodal, processor, tokenizer = load_model_inputs(
        str(model_path),
        trust_remote_code=config.trust_remote_code,
        token=hf_token,
        revision=config.revision,
    )
    if multimodal:
        console.print(
            "[yellow]⚠ Multimodal checkpoint: calibration is"
            " text-only, so the vision tower's activation statistics"
            " are not represented.[/yellow]"
        )

    if config.chat_template:
        template_path = Path(config.chat_template)
        if not template_path.is_file():
            raise AftError(f"Chat template file not found: {template_path}")
        tokenizer.chat_template = template_path.read_text()
        console.print(f"[cyan]Chat template override: {template_path}[/cyan]")

    console.print("[cyan]Building calibration dataset...[/cyan]")
    calibration = get_calibration_data(
        tokenizer,
        config.calibration_dataset,
        config.n_calibration_samples,
        config.calibration_seq_len,
        use_chat_template=config.use_chat_template,
    )

    if is_fp8:
        quant_cfg = GptqCfg(bits=8, format=FORMAT.FP8)
    else:
        quant_cfg = GptqCfg(
            bits=config.bits,
            group_size=config.group_size,
            desc_act=config.desc_act,
        )

    console.print(f"[cyan]Loading model for quantization: {model_path}[/cyan]")
    model_dtype = resolve_dtype(hf_config)
    logger.info("Quantizing from dtype {}", model_dtype)
    try:
        model = GPTQModel.from_pretrained(
            str(model_path),
            quantize_config=quant_cfg,
            torch_dtype=model_dtype,
            trust_remote_code=config.trust_remote_code,
        )
    except (OSError, RuntimeError, ValueError) as e:
        logger.error("GPTQModel could not load {}: {}", model_path, e)
        raise AftError(
            f"GPTQModel could not load this model.\n"
            f"  Model type:    {hf_config.model_type}\n"
            f"  This usually means the installed gptqmodel does not\n"
            f"  support the architecture yet. Check that gptqmodel and\n"
            f"  transformers are new enough for '{hf_config.model_type}'."
        ) from e

    return model, processor, hf_config, calibration


@dataclass
class QuantizedArtifact:
    """Everything needed to persist one quantized model directory."""

    model: Any
    processor: Any
    output: Path
    model_path: Path
    config: QuantizeConfig
    quant_label: str
    vllm_quant_arg: str
    n_calibration_samples: int

    def save(self) -> None:
        """Save weights, processor, aux files, sanitized configs, provenance."""
        self.model.save_quantized(str(self.output))
        self.processor.save_pretrained(str(self.output))
        copy_auxiliary_files(self.model_path, self.output)
        sanitize_saved_config(self.output)
        write_provenance(
            self.output,
            source=str(self.model_path),
            config=self.config,
            quant_label=self.quant_label,
            revision=self.config.revision,
            n_calibration_samples=self.n_calibration_samples,
        )

        logger.info("{} model saved to {}", self.quant_label, self.output)
        console.print(f"[green]✓ {self.quant_label} → {self.output}[/green]")
        console.print(
            f"[dim]  vLLM: --model {self.output}"
            f" --quantization {self.vllm_quant_arg}[/dim]"
        )
