"""LoRA target discovery, auxiliary files, and version reporting."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
from pathlib import Path

import torch
from loguru import logger

from aft.errors import AftError
from aft.version import __version__

#: Files that are part of the model's input contract but are not weights.
#: They must follow the model through merge and quantization or the output
#: directory will not load.
AUXILIARY_FILES: tuple[str, ...] = (
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "video_preprocessor_config.json",
)

#: Module name suffixes that are commonly quantizable linear projections.
#: Used only as a *filter* over modules actually present on the model, never
#: as a hard-coded assumption about the architecture.
LORA_CANDIDATE_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj",
    "out_proj",
    "gate_up_proj",
)


def _linear_leaf_names(model: torch.nn.Module) -> set[str]:
    """Names of 2-D-weight leaf modules (the quantizable linear projections)."""
    names: set[str] = set()
    for name, module in model.named_modules():
        if not name:
            continue
        weight = getattr(module, "weight", None)
        if weight is None or getattr(weight, "ndim", 0) != 2:
            continue
        if len(list(module.children())) > 0:
            continue
        names.add(name.split(".")[-1])
    return names


def discover_lora_targets(
    model: torch.nn.Module, explicit: list[str] | None = None
) -> list[str]:
    """Determine LoRA target module names for the *actual* loaded model.

    Rather than assuming Llama/Qwen layer names, this inspects the module tree
    and keeps only candidate projection names that really exist.  Fails closed
    with an actionable error when nothing matches, instead of silently
    training an adapter that touches almost nothing.
    """
    if explicit:
        logger.info("Using explicit LoRA target modules: {}", ", ".join(explicit))
        return explicit

    leaf_names = _linear_leaf_names(model)
    targets = sorted(n for n in leaf_names if n in LORA_CANDIDATE_SUFFIXES)
    if not targets:
        raise AftError(
            "Could not discover any LoRA target modules on this model.\n"
            f"  Linear leaf module names found: "
            f"{', '.join(sorted(leaf_names)[:20]) or '(none)'}\n"
            "  This architecture is not covered by the default projection\n"
            "  names. Pass --target-modules with an explicit comma-separated\n"
            "  list to proceed."
        )

    missing = sorted(set(LORA_CANDIDATE_SUFFIXES) - leaf_names)
    logger.info("Discovered LoRA target modules: {}", ", ".join(targets))
    logger.debug("Candidate names not present on this model: {}", ", ".join(missing))
    return targets


def copy_auxiliary_files(source: str | Path, destination: Path) -> list[str]:
    """Copy processor/chat-template files from a local model dir to the output.

    ``save_pretrained`` on the model and tokenizer does not emit these, so
    without this step a multimodal quantized artifact is unloadable.
    """
    src = Path(source)
    if not src.is_dir():
        raise AftError(f"Model directory not found: {src}")

    copied: list[str] = []
    for name in AUXILIARY_FILES:
        candidate = src / name
        if candidate.is_file() and not (destination / name).exists():
            shutil.copy2(candidate, destination / name)
            copied.append(name)
    if copied:
        logger.info(
            "Copied auxiliary files to {}: {}",
            destination,
            ", ".join(copied),
        )
    return copied


def persist_chat_template_override(output: Path, chat_template: str | None) -> None:
    """Write the configured chat template last so it wins over copied files."""
    if chat_template is None:
        return
    (output / "chat_template.jinja").write_text(Path(chat_template).read_text())


def library_versions() -> dict[str, str]:
    """Collect version strings for provenance."""
    return {
        "aft": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "gptqmodel": importlib.metadata.version("gptqmodel"),
    }
