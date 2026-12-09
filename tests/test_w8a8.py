"""Tests for the isolated W8A8 backend orchestration."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import aft.w8a8 as w8a8
from aft.errors import AftError


def _write_artifact(path: Path, *, quant_method: str = "compressed-tensors") -> None:
    path.mkdir()
    config = {
        "quantization_config": {
            "quant_method": quant_method,
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 8, "type": "int"},
                    "input_activations": {"num_bits": 8, "type": "int"},
                }
            },
        }
    }
    (path / "config.json").write_text(json.dumps(config))
    save_file(
        {"model.layers.0.mlp.down_proj.weight_scale": torch.ones(1)},
        str(path / "model.safetensors"),
    )


def test_validate_artifact_accepts_w8a8(tmp_path: Path) -> None:
    output = tmp_path / "out"
    _write_artifact(output)
    w8a8._validate_artifact(output)


def test_validate_artifact_rejects_wrong_quant_method(tmp_path: Path) -> None:
    output = tmp_path / "out"
    _write_artifact(output, quant_method="awq")
    with pytest.raises(AftError, match="compressed-tensors"):
        w8a8._validate_artifact(output)


def test_validate_artifact_rejects_missing_scales(tmp_path: Path) -> None:
    output = tmp_path / "out"
    _write_artifact(output)
    (output / "model.safetensors").unlink()
    save_file(
        {"model.layers.0.mlp.down_proj.weight": torch.ones(1)},
        str(output / "model.safetensors"),
    )
    with pytest.raises(AftError, match="weight_scale"):
        w8a8._validate_artifact(output)


def test_worker_command_prefers_venv(tmp_path: Path) -> None:
    project = tmp_path / "backend"
    python = project / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    (project / "worker.py").write_text("")
    (project / "pyproject.toml").write_text("")

    command = w8a8._worker_command(project, ["--model", "m"])

    assert command == [str(python), str(project / "worker.py"), "--model", "m"]


def test_worker_command_falls_back_to_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "backend"
    project.mkdir()
    (project / "worker.py").write_text("")
    (project / "pyproject.toml").write_text("")
    monkeypatch.setattr(w8a8.shutil, "which", lambda _: "/usr/bin/uv")

    command = w8a8._worker_command(project, [])

    assert command[:4] == ["/usr/bin/uv", "run", "--project", str(project)]


def test_backend_project_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "backend"
    project.mkdir()
    (project / "pyproject.toml").write_text("")
    monkeypatch.setenv("AFT_W8A8_BACKEND", str(project))

    assert w8a8._backend_project() == project


def test_backend_project_missing_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AFT_W8A8_BACKEND", str(tmp_path / "missing"))
    with pytest.raises(AftError, match="pyproject.toml"):
        w8a8._backend_project()


def test_save_calibration_round_trip(tmp_path: Path) -> None:
    from datasets import load_from_disk

    calibration = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 1]),
        }
    ]
    path = tmp_path / "calibration"
    w8a8._save_calibration(calibration, path)

    dataset = load_from_disk(str(path))
    assert dataset.column_names == ["input_ids", "attention_mask"]
    assert dataset[0]["input_ids"] == [1, 2, 3]
    assert dataset[0]["attention_mask"] == [1, 1, 1]
