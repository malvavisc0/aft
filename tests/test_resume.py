"""Unit tests for aft.resume — run/provenance verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import typer

from aft.artifact import write_provenance
from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.resume import (
    RunPaths,
    adapter_complete,
    resume_mismatches,
    verify_resume_compatibility,
    verify_run_record,
)


def _run_paths(base: Path) -> RunPaths:
    return RunPaths(
        adapter=base / "adapter",
        merged=base / "merged",
        quantized=base / "w8a8-int8",
    )


def _make_provenance(tmp_path: Path, **quant_overrides: Any) -> dict[str, Any]:
    out = tmp_path / "quant"
    out.mkdir()
    template = tmp_path / "template.jinja"
    template.write_text("hello")
    cfg = QuantizeConfig(
        bits=8,
        format="gptq",
        group_size=128,
        desc_act=False,
        calibration_dataset="fineweb-edu",
        n_calibration_samples=512,
        calibration_seq_len=2048,
        use_chat_template=True,
        chat_template=str(template),
        smoothing_strength=0.8,
        ignore_layers=["lm_head"],
        strict_layer_coverage=True,
        **quant_overrides,
    )
    write_provenance(
        out,
        source="/models/run/merged",
        config=cfg,
        quant_label="GPTQ Int8",
        revision="rev1",
        n_calibration_samples=512,
    )
    return json.loads((out / "aft_provenance.json").read_text())


def _cfg_from_prov(tmp_path: Path, **overrides: Any) -> QuantizeConfig:
    template = tmp_path / "template.jinja"
    data: dict[str, Any] = {
        "bits": 8,
        "format": "gptq",
        "group_size": 128,
        "desc_act": False,
        "calibration_dataset": "fineweb-edu",
        "n_calibration_samples": 512,
        "calibration_seq_len": 2048,
        "use_chat_template": True,
        "chat_template": str(template),
        "smoothing_strength": 0.8,
        "ignore_layers": ["lm_head"],
        "strict_layer_coverage": True,
        "revision": "rev1",
    }
    data.update(overrides)
    return QuantizeConfig(**data)


class TestResumeMismatches:
    def test_matching_provenance_has_no_mismatches(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        cfg = _cfg_from_prov(tmp_path)
        assert resume_mismatches(prov, cfg, "/models/run/merged") == []

    def test_detects_desc_act_change(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        cfg = _cfg_from_prov(tmp_path, desc_act=True)
        mismatches = resume_mismatches(prov, cfg)
        assert any("desc_act" in mismatch for mismatch in mismatches)

    def test_detects_calibration_change(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        cfg = _cfg_from_prov(tmp_path, n_calibration_samples=64)
        mismatches = resume_mismatches(prov, cfg)
        assert any("requested_samples" in mismatch for mismatch in mismatches)

    def test_detects_chat_template_content_change(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        (tmp_path / "template.jinja").write_text("changed")
        cfg = _cfg_from_prov(tmp_path)
        mismatches = resume_mismatches(prov, cfg)
        assert any("chat_template_sha256" in mismatch for mismatch in mismatches)

    def test_detects_revision_change(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        cfg = _cfg_from_prov(tmp_path, revision="rev2")
        mismatches = resume_mismatches(prov, cfg)
        assert any("source_revision" in mismatch for mismatch in mismatches)

    def test_detects_source_model_change(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        cfg = _cfg_from_prov(tmp_path)
        mismatches = resume_mismatches(
            prov, cfg, expected_source="/models/other/merged"
        )
        assert any("source_model" in mismatch for mismatch in mismatches)

    def test_missing_field_raises_key_error(self, tmp_path: Path) -> None:
        prov = _make_provenance(tmp_path)
        del prov["calibration"]["chat_template_sha256"]
        cfg = _cfg_from_prov(tmp_path)
        with pytest.raises(KeyError):
            resume_mismatches(prov, cfg)


class TestVerifyResumeCompatibility:
    def test_refuses_mismatched_artifact(self, tmp_path: Path) -> None:
        quant_dir = tmp_path / "quant"
        quant_dir.mkdir()
        template = tmp_path / "template.jinja"
        template.write_text("hello")
        cfg = QuantizeConfig(
            bits=8,
            format="gptq",
            desc_act=False,
            chat_template=str(template),
            revision="rev1",
        )
        write_provenance(
            quant_dir,
            source="/models/run/merged",
            config=cfg,
            quant_label="GPTQ Int8",
            revision="rev1",
            n_calibration_samples=1,
        )
        with pytest.raises(typer.Exit):
            verify_resume_compatibility(
                quant_dir,
                QuantizeConfig(
                    bits=8,
                    format="gptq",
                    desc_act=True,
                    chat_template=str(template),
                    revision="rev1",
                ),
            )

    def test_weights_without_provenance_refused(self, tmp_path: Path) -> None:
        (tmp_path / "model.safetensors").touch()
        with pytest.raises(AftError, match="no aft_provenance.json"):
            verify_resume_compatibility(tmp_path, QuantizeConfig())


class TestRunRecord:
    def _write_record(self, base: Path, resume: bool) -> None:
        verify_run_record(
            _run_paths(base),
            {"train": {"epochs": 1}, "quantization": {"bits": 8}},
            resume=resume,
        )

    def test_writes_and_accepts_matching_record(self, tmp_path: Path) -> None:
        self._write_record(tmp_path, resume=False)
        assert (tmp_path / "aft_run.json").is_file()
        self._write_record(tmp_path, resume=True)

    def test_refuses_changed_configuration(self, tmp_path: Path) -> None:
        self._write_record(tmp_path, resume=False)
        with pytest.raises(typer.Exit):
            verify_run_record(
                _run_paths(tmp_path),
                {"train": {"epochs": 2}, "quantization": {"bits": 8}},
                resume=True,
            )

    def test_refuses_existing_outputs_without_record(self, tmp_path: Path) -> None:
        (tmp_path / "merged").mkdir()
        (tmp_path / "merged" / "model.safetensors").touch()
        with pytest.raises(AftError, match="no aft_run.json"):
            self._write_record(tmp_path, resume=True)


class TestAdapterComplete:
    def test_requires_config_and_weights(self, tmp_path: Path) -> None:
        (tmp_path / "adapter_config.json").write_text("{}")
        assert adapter_complete(tmp_path) is False
        (tmp_path / "adapter_model.safetensors").touch()
        assert adapter_complete(tmp_path) is True
