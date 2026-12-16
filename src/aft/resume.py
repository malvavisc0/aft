"""Resume verification and run-record persistence for `aft run`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from aft.artifact import chat_template_sha256
from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.ui import console


@dataclass(frozen=True)
class RunPaths:
    """Output directories owned by one `aft run` invocation."""

    adapter: Path
    merged: Path
    quantized: Path


def _same_source(existing: str, expected: str) -> bool:
    return existing == expected or (
        Path(existing).resolve() == Path(expected).resolve()
    )


def resume_mismatches(
    prov: dict[str, Any],
    quant_cfg: QuantizeConfig,
    expected_source: str | None = None,
) -> list[str]:
    """Compare existing provenance against every requested setting."""
    previous_quant: dict[str, Any] = prov["quantization"]
    previous_cal: dict[str, Any] = prov["calibration"]
    mismatches: list[str] = []

    def compare(label: str, previous: Any, current: Any) -> None:
        if previous != current:
            mismatches.append(f"{label}: existing={previous}, requested={current}")

    for label, current, previous in (
        ("format", quant_cfg.format, previous_quant["format"]),
        ("bits", quant_cfg.bits, previous_quant["bits"]),
        ("group_size", quant_cfg.group_size, previous_quant["group_size"]),
        ("desc_act", quant_cfg.desc_act, previous_quant["desc_act"]),
        (
            "smoothing_strength",
            quant_cfg.smoothing_strength,
            previous_quant["smoothing_strength"],
        ),
        ("ignore_layers", quant_cfg.ignore_layers, previous_quant["ignore_layers"]),
        (
            "strict_layer_coverage",
            quant_cfg.strict_layer_coverage,
            previous_quant["strict_layer_coverage"],
        ),
    ):
        compare(f"quantization.{label}", previous, current)

    for label, current, previous in (
        ("dataset", quant_cfg.calibration_dataset, previous_cal["dataset"]),
        (
            "requested_samples",
            quant_cfg.n_calibration_samples,
            previous_cal["requested_samples"],
        ),
        ("seq_len", quant_cfg.calibration_seq_len, previous_cal["seq_len"]),
        (
            "chat_template_applied",
            quant_cfg.use_chat_template,
            previous_cal["chat_template_applied"],
        ),
        (
            "chat_template_sha256",
            chat_template_sha256(quant_cfg.chat_template),
            previous_cal["chat_template_sha256"],
        ),
        (
            "enable_thinking",
            quant_cfg.enable_thinking,
            previous_cal["enable_thinking"],
        ),
        (
            "reasoning_effort",
            quant_cfg.reasoning_effort,
            previous_cal["reasoning_effort"],
        ),
        (
            "tool_call_format",
            quant_cfg.tool_call_format,
            previous_cal["tool_call_format"],
        ),
    ):
        compare(f"calibration.{label}", previous, current)

    compare("source_revision", prov["source_revision"], quant_cfg.revision)
    if expected_source is not None and not _same_source(
        str(prov["source_model"]), expected_source
    ):
        compare("source_model", prov["source_model"], expected_source)
    return mismatches


def verify_resume_compatibility(
    quant_dir: Path,
    quant_cfg: QuantizeConfig,
    expected_source: str | None = None,
) -> None:
    """Refuse to resume into an output directory built from different settings.

    File existence alone says nothing about *what* produced those files.
    ``aft_provenance.json`` (written by the quantize phase) lets us compare the
    quantization/calibration settings, source model, and source revision
    before reusing them.
    """
    if not quant_dir.exists():
        return
    provenance_path = quant_dir / "aft_provenance.json"
    if not provenance_path.is_file():
        if any(quant_dir.glob("*.safetensors")):
            raise AftError(
                f"Resume: {quant_dir} has weights but no aft_provenance.json,"
                " so it cannot be verified.\n"
                f"  Delete {quant_dir} or drop --resume to rebuild."
            )
        return

    try:
        prov = json.loads(provenance_path.read_text())
    except json.JSONDecodeError as exc:
        raise AftError(
            f"Resume: {provenance_path} is not valid JSON.\n"
            f"  Delete {quant_dir} or drop --resume to rebuild."
        ) from exc
    if not isinstance(prov, dict):
        raise AftError(f"Resume: {provenance_path} does not contain a JSON object.")

    try:
        mismatches = resume_mismatches(prov, quant_cfg, expected_source)
    except KeyError as exc:
        raise AftError(
            f"Resume: {provenance_path} is missing required field {exc}.\n"
            f"  Delete {quant_dir} or drop --resume to rebuild."
        ) from exc
    if mismatches:
        console.print(
            "[red]✗ Refusing to resume: the existing artifact was built with"
            " different settings.[/red]"
        )
        for mismatch in mismatches:
            console.print(f"[red]    {mismatch}[/red]")
        console.print(
            f"[red]  Source model on disk: {prov['source_model']}[/red]\n"
            f"[red]  Delete {quant_dir} or drop --resume to rebuild.[/red]"
        )
        raise typer.Exit(1)

    console.print(f"[green]✓ Resume: verified existing artifact in {quant_dir}[/green]")


def adapter_complete(adapter_dir: Path) -> bool:
    """Whether an adapter directory contains both config and weight files."""
    weights = (
        adapter_dir / "adapter_model.safetensors",
        adapter_dir / "adapter_model.bin",
    )
    return (adapter_dir / "adapter_config.json").is_file() and any(
        path.is_file() for path in weights
    )


def _settings_mismatches(existing: Any, current: Any, prefix: str = "") -> list[str]:
    """Recursively list differing values between persisted and requested config."""
    if isinstance(existing, dict) and isinstance(current, dict):
        mismatches: list[str] = []
        for key in sorted(set(existing) | set(current)):
            label = f"{prefix}.{key}" if prefix else str(key)
            if key not in existing:
                mismatches.append(f"{label}: missing in existing run")
            elif key not in current:
                mismatches.append(f"{label}: missing in requested run")
            else:
                mismatches.extend(
                    _settings_mismatches(existing[key], current[key], label)
                )
        return mismatches
    if existing != current:
        return [f"{prefix or 'config'}: existing={existing!r}, requested={current!r}"]
    return []


def verify_run_record(paths: RunPaths, record: dict[str, Any], *, resume: bool) -> None:
    """Persist full run settings and verify them before resuming."""
    base_dir = paths.adapter.parent
    record_path = base_dir / "aft_run.json"
    if resume and record_path.is_file():
        try:
            existing = json.loads(record_path.read_text())
        except json.JSONDecodeError as exc:
            raise AftError(
                f"Resume: {record_path} is not valid JSON.\n"
                f"  Delete {base_dir} or drop --resume to rebuild."
            ) from exc
        mismatches = _settings_mismatches(existing, record)
        if mismatches:
            console.print(
                "[red]✗ Refusing to resume: the existing run used different"
                " configuration.[/red]"
            )
            for mismatch in mismatches:
                console.print(f"[red]    {mismatch}[/red]")
            console.print(
                f"[red]  Delete {base_dir} or drop --resume to rebuild.[/red]"
            )
            raise typer.Exit(1)
    elif resume:
        existing_outputs = (
            adapter_complete(paths.adapter)
            or any(paths.merged.glob("*.safetensors"))
            or any(paths.quantized.glob("*.safetensors"))
        )
        if existing_outputs:
            raise AftError(
                f"Resume: {base_dir} has existing outputs but no aft_run.json,"
                " so the run configuration cannot be verified.\n"
                f"  Delete {base_dir} or drop --resume to rebuild."
            )
    base_dir.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
