"""Model config, dtype, and processor/tokenizer loading."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import torch

from aft.errors import AftError

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def hf_token_from_env() -> str | None:
    """HuggingFace API token from the environment, or ``None`` if unset."""
    return os.getenv("HF_TOKEN") or None


def _raw_config_attr(config: Any, name: str) -> Any:
    """Read an attribute without triggering transformers deprecation properties."""
    if isinstance(config, dict):
        return config.get(name)
    data = vars(config)
    return data.get(name)


def resolve_dtype(hf_config: Any) -> torch.dtype:
    """Resolve the checkpoint dtype from a HuggingFace config.

    Handles all three shapes seen in the wild:

    * the modern top-level ``dtype`` key,
    * the legacy ``torch_dtype`` key,
    * a nested ``text_config`` on multimodal models,

    and coerces string values (e.g. ``"bfloat16"``) into real ``torch.dtype``
    objects.

    Raises:
        AftError: When no dtype can be resolved.  Loading a model at the
            wrong dtype silently corrupts the weights, so we refuse to guess.
    """
    text_config = _raw_config_attr(hf_config, "text_config")
    candidates: list[Any] = [
        _raw_config_attr(hf_config, "dtype"),
        _raw_config_attr(hf_config, "torch_dtype"),
    ]
    if text_config is not None:
        candidates.append(_raw_config_attr(text_config, "dtype"))
        candidates.append(_raw_config_attr(text_config, "torch_dtype"))

    for value in candidates:
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str):
            resolved = getattr(torch, value.replace("torch.", ""), None)
            if isinstance(resolved, torch.dtype):
                return resolved

    raise AftError(
        "Could not resolve checkpoint dtype from config.\n"
        "  Checked: dtype, torch_dtype, text_config.dtype,"
        " text_config.torch_dtype.\n"
        "  Loading at the wrong dtype silently corrupts weights,"
        " so we refuse to guess.\n"
        "  Fix the model config so it declares an explicit dtype."
    )


def dtype_bytes(dtype: torch.dtype) -> int:
    """Bytes per parameter for a torch dtype.

    Uses ``torch.finfo`` for floating-point and ``torch.iinfo`` for integer
    types, so int8 correctly yields 1 (not a silent fallback of 2).
    """
    if dtype.is_floating_point:
        return torch.finfo(dtype).bits // 8
    return torch.iinfo(dtype).bits // 8


def is_multimodal(hf_config: Any) -> bool:
    """Whether the config describes a conditional-generation (multimodal) model."""
    architectures = getattr(hf_config, "architectures", None)
    if architectures is not None and any(
        str(arch).endswith("ForConditionalGeneration") for arch in architectures
    ):
        return True
    return getattr(hf_config, "vision_config", None) is not None


def materialize_model_dir(
    model_ref: str | Path,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Resolve a local model directory or snapshot a HuggingFace repo ID."""
    path = Path(model_ref).expanduser()
    if path.is_dir():
        return path.resolve()
    ref = str(model_ref)
    if isinstance(model_ref, Path) or not _HF_REPO_ID_RE.match(ref):
        raise AftError(f"Model directory not found: {path}")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(repo_id=ref, revision=revision, token=token)
    except (OSError, ValueError) as exc:
        raise AftError(f"Could not download model '{ref}': {exc}") from exc
    return Path(snapshot).resolve()


def auto_model_class(hf_config: Any) -> Any:
    """Pick the right AutoModel class for the architecture.

    ``AutoModelForCausalLM`` is wrong for ``*ForConditionalGeneration``
    checkpoints: it either raises or silently discards the vision tower.
    """
    if is_multimodal(hf_config):
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText

    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM


def load_config(
    model_ref: str,
    *,
    trust_remote_code: bool,
    token: str | None,
    revision: str | None = None,
) -> Any:
    """Load the model config without downloading weights."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(
        model_ref,
        trust_remote_code=trust_remote_code,
        token=token,
        revision=revision,
    )


def load_processor(
    model_ref: str,
    *,
    multimodal: bool,
    trust_remote_code: bool,
    token: str | None,
    revision: str | None = None,
) -> Any:
    """Load an ``AutoProcessor`` for multimodal models, else an ``AutoTokenizer``.

    Multimodal checkpoints ship ``preprocessor_config.json`` /
    ``processor_config.json``; loading only the tokenizer drops the vision
    path and produces an output directory that cannot be served.

    For multimodal models, a failure to load ``AutoProcessor`` is raised —
    silently falling back to the tokenizer would produce a broken artifact.
    For text-only models, ``AutoTokenizer`` is the correct loader and
    ``AutoProcessor`` is never attempted.
    """
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = dict(
        trust_remote_code=trust_remote_code,
        token=token,
        revision=revision,
    )
    if multimodal:
        from transformers import AutoProcessor

        try:
            return AutoProcessor.from_pretrained(model_ref, **kwargs)
        except (OSError, RuntimeError, ValueError) as exc:
            raise AftError(
                f"AutoProcessor failed to load for multimodal model"
                f" '{model_ref}': {exc}\n"
                f"  The vision path cannot be silently dropped — the"
                f" output artifact would be unloadable for serving."
            ) from exc
    return AutoTokenizer.from_pretrained(model_ref, fix_mistral_regex=True, **kwargs)


def tokenizer_of(processor: Any) -> Any:
    """Return the tokenizer belonging to a processor (or the processor itself)."""
    return getattr(processor, "tokenizer", processor)


def load_model_inputs(
    model_ref: str,
    *,
    trust_remote_code: bool,
    token: str | None,
    revision: str | None = None,
) -> tuple[Any, bool, Any, Any]:
    """Load config, detect multimodality, and load the processor/tokenizer.

    Returns:
        ``(hf_config, multimodal, processor, tokenizer)``
    """
    hf_config = load_config(
        model_ref,
        trust_remote_code=trust_remote_code,
        token=token,
        revision=revision,
    )
    multimodal = is_multimodal(hf_config)
    processor = load_processor(
        model_ref,
        multimodal=multimodal,
        trust_remote_code=trust_remote_code,
        token=token,
        revision=revision,
    )
    tokenizer = tokenizer_of(processor)
    return hf_config, multimodal, processor, tokenizer
