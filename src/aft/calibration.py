"""Calibration dataset loading and tokenization for quantization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from aft.cleaning import (
    flatten_row_to_text,
    resolve_dataset_split,
    supported_text_columns,
)
from aft.config import QuantizeConfig
from aft.dataprep import normalize_message
from aft.errors import AftError
from aft.ui import console

# Minimum character length for calibration text samples.
MIN_CALIBRATION_TEXT_LEN = 100
_STRUCTURED_ROLES = frozenset({"system", "user", "assistant", "tool"})


@dataclass(frozen=True)
class _CalibrationSample:
    """One calibration row: flattened text plus optional structured messages."""

    text: str
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None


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


def _require_chat_template(tokenizer: Any) -> None:
    if not getattr(tokenizer, "chat_template", None):
        raise AftError(
            "use_chat_template=True but the tokenizer has no chat_template.\n"
            "  Pass --chat-template <file> to use a local template, or"
            " --no-chat-template to calibrate on raw text."
        )


def apply_chat_template(tokenizer: Any, text: str, config: QuantizeConfig) -> str:
    """Wrap raw calibration text in the model's own chat template.

    Instruction-tuned models see templated input at serving time; calibrating
    on bare web text shifts the activation statistics GPTQ measures.

    Raises:
        AftError: When the tokenizer has no chat template.  Silently falling
            back to raw text would produce wrong activation statistics.
    """
    _require_chat_template(tokenizer)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=config.enable_thinking,
        reasoning_effort=config.reasoning_effort,
        tool_call_format=config.tool_call_format,
    )


def apply_chat_template_override(
    tokenizer: Any, chat_template: str | None, processor: Any | None = None
) -> None:
    """Replace the tokenizer's (and processor's) bundled chat template."""
    if chat_template is None:
        return
    path = Path(chat_template)
    if not path.is_file():
        raise AftError(f"Chat template file not found: {path}")
    content = path.read_text()
    tokenizer.chat_template = content
    if processor is not None and processor is not tokenizer:
        processor.chat_template = content
    console.print(f"[cyan]Chat template override: {path}[/cyan]")


def _parse_json_list(value: object) -> list[Any] | None:
    if isinstance(value, list):
        return value
    if value is None:
        return None
    if not isinstance(value, str):
        raise AftError(f"Expected a JSON list; got {type(value).__name__}.")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise AftError("Expected a JSON-encoded list.") from exc
    if not isinstance(parsed, list):
        raise AftError(f"Expected a JSON list; got {type(parsed).__name__}.")
    return parsed


def _normalized_messages(raw_msgs: list[Any]) -> list[dict[str, Any]] | None:
    messages: list[dict[str, Any]] = []
    for message in raw_msgs:
        if not isinstance(message, dict) or message.get("role") not in (
            _STRUCTURED_ROLES
        ):
            return None
        messages.append(normalize_message(message))
    if not messages:
        return None
    return messages


def _parse_tools(row: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    if "tools" not in row or row["tools"] is None:
        return None
    parsed = _parse_json_list(row["tools"])
    if parsed is None:
        return None
    tools: list[dict[str, Any]] = []
    for tool in parsed:
        if not isinstance(tool, dict):
            raise AftError("Row tools must be a list of objects.")
        tools.append(tool)
    if not tools:
        return None
    return tools


def _structured_messages(
    row: Mapping[str, Any], preferred_field: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None] | None:
    """Extract OpenAI-style messages/tools when the row has them."""
    fields = ("messages", "conversations")
    if preferred_field in fields:
        fields = (
            preferred_field,
            *(field for field in fields if field != preferred_field),
        )
    for field in fields:
        if field not in row:
            continue
        raw_msgs = _parse_json_list(row[field])
        if raw_msgs is None:
            continue
        messages = _normalized_messages(raw_msgs)
        if messages is None:
            continue
        return messages, _parse_tools(row)
    return None


def _sample_from_text(
    row: Mapping[str, Any], raw: str, preferred_field: str | None
) -> _CalibrationSample | None:
    text = raw.strip()
    if len(text) <= MIN_CALIBRATION_TEXT_LEN:
        return None
    structured = _structured_messages(row, preferred_field)
    if structured is None:
        return _CalibrationSample(text=text)
    messages, tools = structured
    return _CalibrationSample(text=text, messages=messages, tools=tools)


def _sample_from_row(
    row: Mapping[str, Any], preferred_field: str | None
) -> _CalibrationSample | None:
    raw = flatten_row_to_text(row, preferred_field)
    if raw is None:
        return None
    return _sample_from_text(row, raw, preferred_field)


def _collect_samples(
    data: Any, n_samples: int, preferred_field: str | None
) -> list[_CalibrationSample]:
    """Pull up to ``n_samples`` non-empty samples from a streaming dataset."""
    samples: list[_CalibrationSample] = []
    for row in data:
        sample = _sample_from_row(row, preferred_field)
        if sample is None:
            continue
        samples.append(sample)
        if len(samples) >= n_samples:
            break
    return samples


def _load_registry_calibration(
    hf_datasets: Any,
    dataset_name: str,
    n_samples: int,
    *,
    token: str | None = None,
) -> list[_CalibrationSample]:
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
    if token is not None:
        load_kwargs["token"] = token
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
    return _collect_samples(data, n_samples, preferred_field)


def _load_jsonl_calibration(path: Path, n_samples: int) -> list[_CalibrationSample]:
    """Load calibration samples from a local JSONL file."""
    if not path.is_file():
        raise AftError(f"Calibration path is not a file: {path}")
    samples: list[_CalibrationSample] = []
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
        sample = _sample_from_text(row, raw, None)
        if sample is None:
            continue
        samples.append(sample)
        if len(samples) >= n_samples:
            break
    return samples


def _load_hf_calibration(
    hf_datasets: Any,
    dataset_name: str,
    n_samples: int,
    *,
    token: str | None = None,
) -> list[_CalibrationSample]:
    """Load calibration samples from an arbitrary HF dataset repo id."""
    console.print(
        f"[cyan]'{dataset_name}' is not a known alias or local file"
        f" — trying it as a HuggingFace dataset"
        f" ({n_samples} samples)...[/cyan]"
    )
    split = resolve_dataset_split(dataset_name, "train", token=token)
    load_kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if token is not None:
        load_kwargs["token"] = token
    data = hf_datasets.load_dataset(dataset_name, **load_kwargs)
    return _collect_samples(data, n_samples, None)


def _resolve_calibration_samples(
    dataset_name: str, n_samples: int, *, token: str | None = None
) -> list[_CalibrationSample]:
    """Resolve a calibration source name into raw samples."""
    import datasets as hf_datasets

    if is_calibration_alias(dataset_name):
        return _load_registry_calibration(
            hf_datasets, dataset_name, n_samples, token=token
        )

    p = Path(dataset_name).expanduser()
    if p.exists():
        return _load_jsonl_calibration(p, n_samples)
    return _load_hf_calibration(hf_datasets, dataset_name, n_samples, token=token)


def _render_sample(
    tokenizer: Any, sample: _CalibrationSample, config: QuantizeConfig
) -> str:
    """Render one sample through the template, preserving structure if present."""
    if sample.messages is None:
        return apply_chat_template(tokenizer, sample.text, config)
    _require_chat_template(tokenizer)
    return tokenizer.apply_chat_template(
        sample.messages,
        tools=sample.tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=config.enable_thinking,
        reasoning_effort=config.reasoning_effort,
        tool_call_format=config.tool_call_format,
    )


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
    tokenizer: Any, config: QuantizeConfig, *, token: str | None = None
) -> list[dict[str, Any]]:
    """Build tokenized calibration samples for GPTQ / FP8 / W8A8 quantization."""
    samples = _resolve_calibration_samples(
        config.calibration_dataset,
        config.n_calibration_samples,
        token=token,
    )

    if not samples:
        raise AftError(
            f"Calibration source '{config.calibration_dataset}' produced no"
            f" usable samples.\n"
            f"  Every row was empty or shorter than"
            f" {MIN_CALIBRATION_TEXT_LEN} characters."
        )
    if len(samples) < config.n_calibration_samples:
        logger.warning(
            "Only {} of the requested {} calibration samples were available",
            len(samples),
            config.n_calibration_samples,
        )

    if config.use_chat_template:
        _require_chat_template(tokenizer)
        console.print("[cyan]Applying the model's chat template.[/cyan]")
        texts = [_render_sample(tokenizer, sample, config) for sample in samples]
    else:
        texts = [sample.text for sample in samples]

    return _tokenize_calibration(tokenizer, texts, config.calibration_seq_len)
