"""W8A8 INT8 + SmoothQuant via the isolated llm-compressor backend.

GPTQModel is weight-only; W8A8 activation quantization comes from
llm-compressor, whose torch/transformers pins conflict with the training
stack.  It therefore runs in its own uv project (`backends/w8a8`) and this
module is only the orchestrator: it prepares calibration data, invokes the
worker, and validates/assembles the compressed-tensors artifact.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from loguru import logger

from aft.artifact import write_provenance
from aft.calibration import (
    apply_chat_template_override,
    get_calibration_data,
)
from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.model_loading import hf_token_from_env, load_model_inputs
from aft.model_utils import copy_auxiliary_files, persist_chat_template_override
from aft.quant_spec import QuantSpec, validate_quant_config
from aft.ui import console

_BACKEND_RELATIVE = Path("backends") / "w8a8"
_BACKEND_ENV = "AFT_W8A8_BACKEND"


def _backend_project() -> Path:
    """Locate the isolated llm-compressor uv project."""
    override = os.getenv(_BACKEND_ENV)
    if override:
        project = Path(override).expanduser().resolve()
        if not (project / "pyproject.toml").is_file():
            raise AftError(f"{_BACKEND_ENV}={project} does not contain pyproject.toml.")
        return project
    for parent in Path(__file__).resolve().parents:
        candidate = parent / _BACKEND_RELATIVE
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise AftError(
        "W8A8 backend project not found. It ships in the source checkout"
        " under backends/w8a8; set AFT_W8A8_BACKEND to its path."
    )


def _worker_command(project: Path, args: list[str]) -> list[str]:
    """Prefer the prepared backend venv; fall back to syncing through uv."""
    worker = project / "worker.py"
    venv_python = project / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return [str(venv_python), str(worker), *args]
    uv = shutil.which("uv")
    if uv is None:
        raise AftError(
            "W8A8 backend is not set up and uv was not found.\n"
            f"  Run: uv sync --project {project}"
        )
    return [uv, "run", "--project", str(project), "python", str(worker), *args]


def _save_calibration(calibration: list[dict[str, Any]], path: Path) -> None:
    """Persist tokenized calibration samples in llm-compressor's schema."""
    from datasets import Dataset

    records = [
        {
            "input_ids": sample["input_ids"].tolist(),
            "attention_mask": sample["attention_mask"].tolist(),
        }
        for sample in calibration
    ]
    Dataset.from_list(records).save_to_disk(str(path))


def _run_worker(
    project: Path,
    workdir: Path,
    args: list[str],
    token: str | None,
) -> None:
    env = os.environ.copy()
    if token is not None:
        env["HF_TOKEN"] = token
    console.print("[cyan]Running isolated llm-compressor W8A8 backend...[/cyan]")
    completed = subprocess.run(
        _worker_command(project, args),
        cwd=str(workdir),
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        raise AftError(
            f"W8A8 backend failed with exit code {completed.returncode}.\n"
            f"  See the backend output above. If its environment is missing:\n"
            f"  uv sync --project {project}"
        )


def _require_quant_config(output: Path) -> None:
    config_path = output / "config.json"
    if not config_path.is_file():
        raise AftError(f"W8A8 backend produced no config.json in {output}.")
    try:
        config = json.loads(config_path.read_text())
    except json.JSONDecodeError as exc:
        raise AftError(f"{config_path} is not valid JSON.") from exc
    if not isinstance(config, dict):
        raise AftError(f"{config_path} is not a JSON object.")
    quant_config = config.get("quantization_config")
    if not isinstance(quant_config, dict):
        raise AftError(f"{config_path} has no quantization_config object.")
    if quant_config.get("quant_method") != "compressed-tensors":
        raise AftError(
            f"{config_path}: expected quant_method 'compressed-tensors',"
            f" got {quant_config.get('quant_method')!r}."
        )
    groups = quant_config.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise AftError(f"{config_path} has no quantization config groups.")
    if not any(_is_w8a8_group(group) for group in groups.values()):
        raise AftError(
            f"{config_path}: no 8-bit weight + 8-bit activation group found."
        )


def _has_weight_scales(shards: list[Path]) -> bool:
    from safetensors import safe_open

    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            keys = handle.keys()
            if any(key.endswith(".weight_scale") for key in keys):
                return True
    return False


def _validate_artifact(output: Path) -> None:
    """Reject a directory that is not a W8A8 compressed-tensors artifact."""
    _require_quant_config(output)
    shards = sorted(output.glob("*.safetensors"))
    if not shards:
        raise AftError(f"W8A8 backend produced no safetensors in {output}.")
    if not _has_weight_scales(shards):
        raise AftError(
            f"{output}: no *.weight_scale tensors found; weights were not quantized."
        )


def _is_w8a8_group(group: object) -> bool:
    if not isinstance(group, dict):
        return False
    weights = group.get("weights")
    inputs = group.get("input_activations")
    return (
        isinstance(weights, dict)
        and isinstance(inputs, dict)
        and weights.get("num_bits") == 8
        and weights.get("type") == "int"
        and inputs.get("num_bits") == 8
        and inputs.get("type") == "int"
    )


def quantize_w8a8(
    model_path: Path,
    output: Path,
    config: QuantizeConfig,
    *,
    token: str | None = None,
    source_model: str | None = None,
    spec: QuantSpec | None = None,
) -> Path:
    """Quantize a merged model to W8A8 INT8 with SmoothQuant.

    The worker runs in the isolated backend environment; this process only
    prepares inputs and validates the resulting compressed-tensors artifact.
    """
    spec = spec or validate_quant_config(config)
    project = _backend_project()
    hf_token = token if token is not None else hf_token_from_env()
    model_path = Path(model_path).resolve()
    output = Path(output).resolve()

    _, multimodal, processor, tokenizer = load_model_inputs(
        str(model_path),
        trust_remote_code=config.trust_remote_code,
        token=hf_token,
        revision=config.revision,
    )
    if multimodal:
        raise AftError(
            "W8A8 INT8 currently supports text-only checkpoints.\n"
            "  The calibration set carries no image/video data, so the vision"
            " tower's activation ranges would be unconstrained."
        )
    apply_chat_template_override(tokenizer, config.chat_template, processor)

    console.print("[cyan]Building calibration dataset...[/cyan]")
    calibration = get_calibration_data(tokenizer, config, token=hf_token)

    with tempfile.TemporaryDirectory(prefix="aft_w8a8_") as tmp:
        workdir = Path(tmp)
        calibration_dir = workdir / "calibration"
        _save_calibration(calibration, calibration_dir)
        manifest_path = workdir / "manifest.json"

        args = [
            "--model",
            str(model_path),
            "--output",
            str(output),
            "--calibration",
            str(calibration_dir),
            "--manifest",
            str(manifest_path),
            "--smoothing-strength",
            str(config.smoothing_strength),
            "--max-seq-length",
            str(config.calibration_seq_len),
            "--ignore-layers",
            ",".join(config.ignore_layers),
        ]
        if config.trust_remote_code:
            args.append("--trust-remote-code")
        if not config.strict_layer_coverage:
            args.append("--allow-partial-coverage")
        _run_worker(project, workdir, args, hf_token)

        if not manifest_path.is_file():
            raise AftError("W8A8 backend produced no coverage manifest.")
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            raise AftError("W8A8 backend manifest is not valid JSON.") from exc
        if not isinstance(manifest, dict):
            raise AftError("W8A8 backend manifest is not a JSON object.")

    _validate_artifact(output)
    processor.save_pretrained(str(output))
    copy_auxiliary_files(model_path, output)
    persist_chat_template_override(output, config.chat_template)
    write_provenance(
        output,
        source=source_model or str(model_path),
        config=config,
        quant_label=spec.label,
        revision=config.revision,
        n_calibration_samples=len(calibration),
        backend=manifest,
    )
    logger.info("W8A8 artifact saved to {}", output)
    console.print(f"[green]✓ {spec.label} → {output}[/green]")
    console.print(f"[dim]  vLLM: --model {output} --quantization {spec.vllm_arg}[/dim]")
    return output
