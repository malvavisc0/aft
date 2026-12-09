"""Calibration dataset loading and tokenization for quantization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from aft.cleaning import (
    flatten_row_to_text,
    resolve_dataset_split,
    supported_text_columns,
)
from aft.errors import AftError
from aft.ui import console

# Minimum character length for calibration text samples.
MIN_CALIBRATION_TEXT_LEN = 100


@dataclass(frozen=True)
class _CalibrationSpec:
    """One preset in the calibration registry."""

    repo: str
    field: str | None = None
    config: str | None = None
    data_dir: str | None = None
    split: str = "train"
    gated: bool = False


#: Maps well-known short names to HuggingFace dataset specs.
#: Code- and agentic-flavored aliases exist so models can calibrate on a
#: distribution closer to their serving traffic instead of general web text.
_HF_CALIBRATION_DATASETS: dict[str, _CalibrationSpec] = {
    "fineweb": _CalibrationSpec(repo="HuggingFaceFW/fineweb", field="text"),
    "fineweb-edu": _CalibrationSpec(repo="HuggingFaceFW/fineweb-edu", field="text"),
    "c4": _CalibrationSpec(repo="allenai/c4", field="text"),
    # Code calibration from the StarCoder training set. The full dataset is
    # 783 GB and cannot be loaded at once; ``data_dir="python"`` streams one
    # language. It is gated — the user must accept the terms on the dataset
    # page and supply HF_TOKEN, or the load fails.
    "starcoder": _CalibrationSpec(
        repo="bigcode/starcoderdata",
        field="content",
        data_dir="python",
        gated=True,
    ),
    # Agentic tool-use calibration from NVIDIA's Nemotron-Agentic-v1.  The
    # dataset has two named splits (no ``train``): ``interactive_agent``
    # (19k judged trajectories) and ``tool_calling`` (316k).  Rows are
    # conversational (``messages`` list), flattened by ``flatten_row_to_text``.
    # Public (CC-BY-4.0), not gated.
    "nemotron-agentic": _CalibrationSpec(
        repo="nvidia/Nemotron-Agentic-v1",
        field="messages",
        split="interactive_agent",
    ),
}


def is_calibration_alias(name: str) -> bool:
    """Whether ``name`` is a named preset in the calibration registry."""
    return name in _HF_CALIBRATION_DATASETS


def apply_chat_template(tokenizer: Any, text: str) -> str:
    """Wrap raw calibration text in the model's own chat template.

    Instruction-tuned models see templated input at serving time; calibrating
    on bare web text shifts the activation statistics GPTQ measures.

    If the template fails to apply, the exception propagates — the whole
    point of ``use_chat_template=True`` is that the user *wants* the template
    applied, and silently falling back to raw text would produce wrong
    activation statistics with only a debug-level log.
    """
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return text
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def apply_chat_template_override(tokenizer: Any, chat_template: str | None) -> None:
    """Replace the tokenizer's bundled chat template with a local file."""
    if chat_template is None:
        return
    path = Path(chat_template)
    if not path.is_file():
        raise AftError(f"Chat template file not found: {path}")
    tokenizer.chat_template = path.read_text()
    console.print(f"[cyan]Chat template override: {path}[/cyan]")


def _collect_texts(data: Any, n_samples: int, preferred_field: str | None) -> list[str]:
    """Pull up to ``n_samples`` non-empty texts from a streaming dataset."""
    texts: list[str] = []
    for row in data:
        raw = flatten_row_to_text(row, preferred_field)
        if raw is None:
            continue
        text = raw.strip()
        if len(text) > MIN_CALIBRATION_TEXT_LEN:
            texts.append(text)
        if len(texts) >= n_samples:
            break
    return texts


def _load_registry_calibration(
    hf_datasets: Any, dataset_name: str, n_samples: int
) -> list[str]:
    """Load a named calibration preset from the registry."""
    spec = _HF_CALIBRATION_DATASETS[dataset_name]
    hf_repo = spec.repo
    preferred_field = spec.field
    config_name = spec.config
    data_dir = spec.data_dir
    split = spec.split
    is_gated = spec.gated
    where = f"{hf_repo}/{data_dir}" if data_dir else hf_repo
    console.print(
        f"[cyan]Loading {where}"
        f"{f' ({config_name})' if config_name else ''}"
        f" split {split}"
        f" for calibration ({n_samples} samples)...[/cyan]"
    )

    load_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config_name:
        load_kwargs["name"] = config_name
    if data_dir:
        load_kwargs["data_dir"] = data_dir
    try:
        data = hf_datasets.load_dataset(hf_repo, **load_kwargs)
    except (OSError, ValueError) as exc:
        if is_gated:
            raise AftError(
                f"Could not load gated dataset '{hf_repo}': {exc}\n"
                f"  Gated datasets require you to accept the access"
                f" terms on the dataset's HF page, and to supply a"
                f" token (HF_TOKEN env var or --token).\n"
                f"  Open: https://huggingface.co/datasets/{hf_repo}"
            ) from exc
        raise
    return _collect_texts(data, n_samples, preferred_field)


def _load_jsonl_calibration(path: Path) -> list[str]:
    """Load calibration texts from a local JSONL file."""
    texts: list[str] = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AftError(
                f"Calibration JSONL line {i}: invalid JSON in {path}"
            ) from exc
        if not isinstance(row, dict):
            raise AftError(
                f"Calibration JSONL line {i}: expected an object in {path},"
                f" got {type(row).__name__}."
            )
        raw = flatten_row_to_text(row, None)
        if raw is None:
            raise AftError(
                f"Calibration JSONL line {i}: no supported text"
                f" column in {path}.\n"
                f"  Expected {supported_text_columns()}.\n"
                f"  Found keys: {', '.join(list(row)[:10])}"
            )
        texts.append(raw)
    return texts


def _load_hf_calibration(
    hf_datasets: Any, dataset_name: str, n_samples: int
) -> list[str]:
    """Load calibration texts from an arbitrary HF dataset repo id."""
    console.print(
        f"[cyan]'{dataset_name}' is not a known alias or local file"
        f" — trying it as a HuggingFace dataset"
        f" ({n_samples} samples)...[/cyan]"
    )
    split = resolve_dataset_split(dataset_name, "train")
    data = hf_datasets.load_dataset(dataset_name, split=split, streaming=True)
    return _collect_texts(data, n_samples, None)


def _resolve_calibration_texts(dataset_name: str, n_samples: int) -> list[str]:
    """Resolve a calibration source name into raw text samples."""
    import datasets as hf_datasets

    if is_calibration_alias(dataset_name):
        return _load_registry_calibration(hf_datasets, dataset_name, n_samples)

    p = Path(dataset_name)
    if p.exists():
        return _load_jsonl_calibration(p)
    return _load_hf_calibration(hf_datasets, dataset_name, n_samples)


def _apply_chat_templates(tokenizer: Any, texts: list[str]) -> list[str]:
    """Wrap each text in the model's chat template, when available."""
    if not getattr(tokenizer, "chat_template", None):
        logger.warning(
            "use_chat_template requested but the tokenizer has"
            " no chat_template; calibrating on raw text"
        )
        return texts
    console.print("[cyan]Applying the model's chat template.[/cyan]")
    return [apply_chat_template(tokenizer, t) for t in texts]


def _tokenize_calibration(
    tokenizer: Any, texts: list[str], seq_len: int
) -> list[dict[str, Any]]:
    """Tokenize texts into per-sample input tensors."""
    samples: list[dict[str, Any]] = []
    skipped = 0
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            max_length=seq_len,
            truncation=True,
            padding=False,
        )
        if enc["input_ids"].numel() == 0:
            skipped += 1
            continue
        samples.append({k: v.squeeze(0) for k, v in enc.items()})

    if skipped:
        logger.warning(
            "Skipped {} calibration samples that tokenized empty",
            skipped,
        )
    if not samples:
        raise AftError("All calibration samples tokenized to zero tokens.")
    console.print(f"[cyan]Prepared {len(samples)} calibration samples.[/cyan]")
    return samples


def get_calibration_data(
    tokenizer: Any,
    dataset_name: str,
    n_samples: int,
    seq_len: int,
    *,
    use_chat_template: bool = False,
) -> list[dict[str, Any]]:
    """Build tokenized calibration samples for GPTQ / FP8 quantization."""
    texts = _resolve_calibration_texts(dataset_name, n_samples)

    if not texts:
        raise AftError(
            f"Calibration source '{dataset_name}' produced no usable"
            f" samples.\n"
            f"  Every row was empty or shorter than"
            f" {MIN_CALIBRATION_TEXT_LEN} characters."
        )
    if len(texts) < n_samples:
        logger.warning(
            "Only {} of the requested {} calibration samples were available",
            len(texts),
            n_samples,
        )

    if use_chat_template:
        texts = _apply_chat_templates(tokenizer, texts)

    return _tokenize_calibration(tokenizer, texts, seq_len)
