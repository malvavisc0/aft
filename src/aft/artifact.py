"""Quantized artifact provenance and post-save config sanitization."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.model_utils import library_versions

#: Machine-local runtime fields gptqmodel writes into its quantization-config
#: ``meta`` that must never reach a published artifact: they either leak an
#: absolute temp path from the build host or record a host-specific VRAM
#: decision that is meaningless to consumers.
_LEAKED_QUANT_META_KEYS: tuple[str, ...] = ("offload_to_disk_path",)


def chat_template_sha256(chat_template: str | None) -> str | None:
    """Hash a chat-template file so resume/provenance can detect changes."""
    if chat_template is None:
        return None
    path = Path(chat_template)
    if not path.is_file():
        raise AftError(f"Chat template file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_provenance(
    output: Path,
    *,
    source: str,
    config: QuantizeConfig,
    quant_label: str,
    revision: str | None,
    n_calibration_samples: int,
    backend: dict[str, Any] | None = None,
) -> None:
    """Record how this artifact was produced, next to the weights."""
    provenance = {
        "source_model": str(source),
        "source_revision": revision,
        "quantization": {
            "label": quant_label,
            "format": config.format,
            "bits": config.bits,
            "group_size": config.group_size,
            "desc_act": config.desc_act,
            "smoothing_strength": config.smoothing_strength,
            "ignore_layers": config.ignore_layers,
            "strict_layer_coverage": config.strict_layer_coverage,
        },
        "calibration": {
            "dataset": config.calibration_dataset,
            "requested_samples": config.n_calibration_samples,
            "actual_samples": n_calibration_samples,
            "seq_len": config.calibration_seq_len,
            "chat_template_applied": config.use_chat_template,
            "chat_template": config.chat_template,
            "chat_template_sha256": chat_template_sha256(config.chat_template),
            "enable_thinking": config.enable_thinking,
            "reasoning_effort": config.reasoning_effort,
            "tool_call_format": config.tool_call_format,
        },
        "versions": library_versions(),
        "cuda_capability": (
            ".".join(map(str, torch.cuda.get_device_capability()))
            if torch.cuda.is_available()
            else None
        ),
    }
    if backend is not None:
        provenance["backend"] = backend
    path = output / "aft_provenance.json"
    path.write_text(json.dumps(provenance, indent=2) + "\n")
    logger.info("Wrote provenance to {}", path)


def _sanitize_json_file(path: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    """Load a JSON file, apply ``mutate`` in place, rewrite if it changed.

    All-or-nothing: if ``mutate`` raises or the result is not
    JSON-serializable, the original file is left untouched and the error
    propagates.
    """
    if not path.is_file():
        return
    raw = path.read_text()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AftError(f"{path} is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise AftError(f"Expected a JSON object in {path}.")
    mutate(data)
    new_raw = json.dumps(data, indent=2) + "\n"
    if new_raw != raw:
        path.write_text(new_raw)


def sanitize_saved_config(output: Path) -> None:
    """Clean gptqmodel-injected blemishes from the saved config files.

    Two classes of problem are corrected:

    * **Spurious top-level ``rope_parameters``.**  gptqmodel's
      ``_normalize_rope_parameters_config_compat`` shim synthesizes a
      top-level ``rope_parameters`` on multimodal configs (e.g. Qwen3.5)
      whose language-model RoPE actually lives under ``text_config``.  The
      synthesized dict falls back to ``rope_theta=10000`` and a plain
      ``default`` rope, silently contradicting the real ``mrope`` config
      under ``text_config``.  It is removed when a legitimate
      ``text_config.rope_parameters`` is present.

    * **Leaked local temp paths.**  The quantization-config ``meta`` records
      ``offload_to_disk_path`` (a ``/tmp/...`` scratch dir from the build
      host).  It is stripped from both ``config.json`` (under
      ``quantization_config.meta``) and ``quantize_config.json`` (under
      ``meta``).

    The original source model's ``rope_parameters`` (which is absent at the
    top level for these architectures) is the intended shape, so this only
    ever removes gptqmodel's additions — it never invents new fields.
    """
    changes: list[str] = []

    def _mutate_main(cfg: dict[str, Any]) -> None:
        text_cfg = cfg.get("text_config")
        if (
            isinstance(text_cfg, dict)
            and isinstance(text_cfg.get("rope_parameters"), dict)
            and isinstance(cfg.get("rope_parameters"), dict)
        ):
            del cfg["rope_parameters"]
            changes.append("removed spurious top-level rope_parameters")

        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, dict):
            meta = qcfg.get("meta")
            if isinstance(meta, dict):
                for key in _LEAKED_QUANT_META_KEYS:
                    if key in meta:
                        del meta[key]
                        changes.append(f"removed {key} from config.json")

    def _mutate_quant(qcfg: dict[str, Any]) -> None:
        meta = qcfg.get("meta")
        if isinstance(meta, dict):
            for key in _LEAKED_QUANT_META_KEYS:
                if key in meta:
                    del meta[key]
                    changes.append(f"removed {key} from quantize_config.json")

    _sanitize_json_file(output / "config.json", _mutate_main)
    _sanitize_json_file(output / "quantize_config.json", _mutate_quant)

    if changes:
        logger.info("Sanitized saved config: {}", "; ".join(changes))
