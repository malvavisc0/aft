"""Safetensors shard resolution and meta-device weight materialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from loguru import logger

from aft.errors import AftError


def _checkpoint_key_candidates(name: str) -> list[str]:
    """Names to try against on-disk checkpoint keys, most specific first.

    Some loaders (e.g. GPTQModel) wrap the HF model in an extra ``.model``
    attribute, so a live parameter's qualified name can carry one more
    leading ``model.`` segment than the key actually stored in the
    safetensors checkpoint. Try the exact name first, then progressively
    strip leading ``model.`` segments.
    """
    candidates = [name]
    stripped = name
    while stripped.startswith("model."):
        stripped = stripped[len("model.") :]
        candidates.append(stripped)
    return candidates


def shards_for(model_path: Path, needed: set[str]) -> list[Path]:
    """Resolve which shard files hold ``needed`` tensors, via the index map.

    A bare ``glob("*.safetensors")`` misses nested layouts and forces every
    shard to be opened.  ``model.safetensors.index.json`` is authoritative, so
    prefer it and only fall back to globbing when it is absent.  A *malformed*
    index is raised on — if the file exists but is corrupt, something is
    seriously wrong with the checkpoint.
    """
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index: dict[str, Any] = json.loads(index_path.read_text())
        except json.JSONDecodeError as exc:
            raise AftError(
                f"Malformed safetensors index: {index_path}\n"
                f"  The file exists but could not be parsed as JSON.\n"
                f"  This usually means the checkpoint is corrupted."
            ) from exc
        weight_map: dict[str, str] = index["weight_map"]
        shard_names: set[str] = set()
        missing: set[str] = set()
        for name in needed:
            for cand in _checkpoint_key_candidates(name):
                if cand in weight_map:
                    shard_names.add(weight_map[cand])
                    break
            else:
                missing.add(name)
        if missing:
            logger.warning(
                "{} tensor(s) absent from the safetensors index (e.g. {})",
                len(missing),
                ", ".join(sorted(missing)[:4]),
            )
        return sorted(model_path / n for n in shard_names)

    return sorted(model_path.rglob("*.safetensors"))


class _MetaInstaller:
    """Install checkpoint tensors over meta params/buffers, preserving ties."""

    def __init__(self, model: torch.nn.Module, found: dict[str, torch.Tensor]) -> None:
        self.model = model
        self.found = found
        self.tied: dict[int, torch.Tensor] = {}

    def install(
        self, name: str, old_tensor: torch.Tensor, *, as_parameter: bool
    ) -> int:
        """Replace one meta tensor; 1 if materialized, 0 if a tied reuse."""
        parts = name.split(".")
        parent = self.model
        for part in parts[:-1]:
            parent = getattr(parent, part)

        storage_key = id(self.found[name])
        value = self.tied.get(storage_key)
        count = 0
        if value is None:
            target_dtype = (
                old_tensor.dtype
                if old_tensor.dtype != torch.float32
                else self.found[name].dtype
            )
            value = self.found[name].to(dtype=target_dtype)
            self.tied[storage_key] = value
            count = 1

        if as_parameter:
            setattr(
                parent,
                parts[-1],
                torch.nn.Parameter(value, requires_grad=old_tensor.requires_grad),
            )
        else:
            parent.register_buffer(parts[-1], value)
        return count

    def install_all(
        self,
        meta_params: dict[str, torch.nn.Parameter],
        meta_buffers: dict[str, torch.Tensor],
    ) -> int:
        """Install every meta param/buffer, preserving tie identity."""
        materialized = 0
        for name, param in meta_params.items():
            materialized += self.install(name, param, as_parameter=True)
        for name, buffer in meta_buffers.items():
            materialized += self.install(name, buffer, as_parameter=False)
        return materialized


def _rope_init_fn(module: torch.nn.Module, config: Any, name: str) -> Any:
    """Resolve the rope init callable for one config-backed rotary module."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rope_params = config.rope_parameters
    rope_type = getattr(module, "rope_type", None) or rope_params.get(
        "rope_type", "default"
    )
    fn = getattr(module, f"compute_{rope_type}_rope_parameters", None)
    if fn is None and rope_type == "default":
        fn = getattr(module, "compute_default_rope_parameters", None)
    if fn is None:
        fn = ROPE_INIT_FUNCTIONS.get(rope_type)
    if fn is None:
        raise AftError(
            f"Cannot recompute meta inv_freq for '{name}': unsupported"
            f" rope_type {rope_type!r}."
        )
    return fn


def _compute_inv_freq(module: torch.nn.Module, name: str) -> torch.Tensor:
    """Compute the rotary ``inv_freq`` buffer for one meta module."""
    config = getattr(module, "config", None)
    if config is not None:
        inv_freq, attention_scaling = _rope_init_fn(module, config, name)(
            config, device=torch.device("cpu")
        )
        cast(Any, module).attention_scaling = attention_scaling
        return inv_freq
    if hasattr(module, "dim") and hasattr(module, "theta"):
        dim = cast(int, module.dim)
        theta = cast(float, module.theta)
        return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    raise AftError(
        f"'{name}.inv_freq' is on the meta device and this module has"
        " neither config/rope_type nor dim/theta to recompute it from."
    )


def _recompute_rope_buffers(model: torch.nn.Module) -> int:
    """Recompute rotary-embedding ``inv_freq`` buffers left on the meta device.

    These are never stored in checkpoints — every HF rotary embedding module
    computes them at ``__init__``, but loaders that construct the model
    lazily/on the meta device skip that computation. Two shapes exist across
    HF architectures:

    * Text/"config-driven" rotary modules (``self.config``, ``self.rope_type``):
      ``inv_freq`` comes from the module's architecture-specific
      ``compute_<rope_type>_rope_parameters`` hook when present, otherwise
      ``ROPE_INIT_FUNCTIONS[rope_type](config, device=...)``.  Attention models
      such as Qwen3.5 vision use per-architecture rope types (e.g. ``axial``)
      that are not in the generic table.
    * Standalone vision rotary modules (``self.dim``, ``self.theta``, no
      config): ``inv_freq = 1 / theta ** (arange(0, dim, 2) / dim)``.
    """
    fixed = 0
    for name, module in model.named_modules():
        buf = getattr(module, "inv_freq", None)
        if buf is None or not buf.is_meta:
            continue
        inv_freq = _compute_inv_freq(module, name)
        module.register_buffer("inv_freq", inv_freq, persistent=False)
        if hasattr(module, "original_inv_freq"):
            module.register_buffer(
                "original_inv_freq", inv_freq.clone(), persistent=False
            )
        fixed += 1
    return fixed


def _load_meta_tensors(needed: set[str], shards: list[Path]) -> dict[str, torch.Tensor]:
    """Read the named tensors from safetensors shards, with key-alias fallback."""
    from safetensors.torch import load_file

    found: dict[str, torch.Tensor] = {}
    remaining = set(needed)
    for shard in shards:
        if not remaining:
            break
        weights = load_file(str(shard), device="cpu")
        for name in list(remaining):
            for cand in _checkpoint_key_candidates(name):
                if cand in weights:
                    found[name] = weights[cand]
                    break
        remaining -= found.keys()
    return found


def _collect_meta(
    model: torch.nn.Module,
) -> tuple[dict[str, torch.nn.Parameter], dict[str, torch.Tensor]]:
    """Return ``(meta_params, meta_buffers)`` still on the meta device."""
    meta_params = {name: p for name, p in model.named_parameters() if p.is_meta}
    meta_buffers = {name: b for name, b in model.named_buffers() if b.is_meta}
    return meta_params, meta_buffers


def _resolve_tied_weights(
    model: torch.nn.Module, found: dict[str, torch.Tensor], all_names: list[str]
) -> None:
    """Fill checkpoint-absent tied weights from their source tensor."""
    tied = getattr(model, "_tied_weights_keys", None)
    if not isinstance(tied, dict):
        return
    for target, source in tied.items():
        source_tensor = next(
            (
                tensor
                for name, tensor in found.items()
                if name == source or name.endswith(f".{source}")
            ),
            None,
        )
        if source_tensor is None:
            continue
        for name in all_names:
            if name == target or name.endswith(f".{target}"):
                found.setdefault(name, source_tensor)


def _resolve_meta_weights(
    model: torch.nn.Module, model_path: Path, all_names: list[str]
) -> dict[str, torch.Tensor]:
    """Locate and load the named tensors from the checkpoint shards."""
    shards = shards_for(model_path, set(all_names))
    if not shards:
        raise AftError(
            f"{len(all_names)} tensors are still on the meta device but"
            f" no safetensors shards were found in {model_path}.\n"
            "  Quantizing now would silently produce garbage weights."
        )
    found = _load_meta_tensors(set(all_names), shards)
    _resolve_tied_weights(model, found, all_names)
    missing = set(all_names) - found.keys()
    if missing:
        raise AftError(
            f"{len(missing)} meta tensor(s) have no value in the checkpoint:\n"
            f"  {', '.join(sorted(missing)[:8])}\n"
            "  Refusing to quantize an incompletely materialized model."
        )
    return found


def materialize_meta_params(model: torch.nn.Module, model_path: Path) -> int:
    """Load real weights for any parameters/buffers stuck on the meta device.

    GPTQModel's loader does not materialize every architecture (sparse MoE
    experts in particular).  This resolves the leftover meta tensors through
    the safetensors *index map*, covers buffers as well as parameters, and
    preserves tied-weight identity so that two names pointing at one storage
    stay tied after replacement.  Rotary-embedding ``inv_freq`` buffers are
    never in the checkpoint and are recomputed directly instead.

    Returns the number of tensors that were materialized.
    """
    _recompute_rope_buffers(model)

    meta_params, meta_buffers = _collect_meta(model)
    if not meta_params and not meta_buffers:
        return 0

    all_names = list(meta_params) + list(meta_buffers)
    logger.warning(
        "Found {} parameters and {} buffers on the meta device after load: {}",
        len(meta_params),
        len(meta_buffers),
        ", ".join(all_names[:8]) + ("..." if len(all_names) > 8 else ""),
    )

    found = _resolve_meta_weights(model, model_path, all_names)
    materialized = _MetaInstaller(model, found).install_all(meta_params, meta_buffers)

    remaining = [n for n, p in model.named_parameters() if p.is_meta]
    if remaining:
        raise AftError(
            f"{len(remaining)} parameter(s) are still on the meta device"
            f" after materialization: {', '.join(remaining[:8])}"
        )

    logger.info("Materialized {} meta tensors from checkpoint", materialized)
    return materialized
