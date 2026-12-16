"""Tests for quantization format validation and serving metadata."""

import pytest

from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.quant_spec import validate_quant_config


def test_w8a8_spec() -> None:
    spec = validate_quant_config(QuantizeConfig(format="w8a8"))
    assert spec.label == "W8A8 Int8 (SmoothQuant)"
    assert spec.vllm_arg == "compressed-tensors"


def test_gptq_spec() -> None:
    spec = validate_quant_config(QuantizeConfig(format="gptq", bits=4))
    assert spec.label == "GPTQ Int4"
    assert spec.vllm_arg == "gptq_marlin"


def test_fp8_spec() -> None:
    spec = validate_quant_config(QuantizeConfig(format="fp8"))
    assert spec.label == "FP8"
    assert spec.vllm_arg == "fp8"


def test_unknown_format_rejected() -> None:
    with pytest.raises(AftError, match="Unknown quantization format"):
        validate_quant_config(QuantizeConfig(format="int3"))


def test_w8a8_smoothing_strength_bounds() -> None:
    with pytest.raises(AftError, match="SmoothQuant strength"):
        validate_quant_config(QuantizeConfig(format="w8a8", smoothing_strength=1.5))


def test_gptq_group_size_rejected() -> None:
    with pytest.raises(AftError, match="group size"):
        validate_quant_config(QuantizeConfig(format="gptq", group_size=7))


def test_w8a8_ignores_gptq_group_size() -> None:
    spec = validate_quant_config(
        QuantizeConfig(format="w8a8", group_size=7, smoothing_strength=0.5)
    )
    assert spec.vllm_arg == "compressed-tensors"


def test_w8a8_rejects_wrong_bit_width() -> None:
    with pytest.raises(AftError, match="bits=8"):
        validate_quant_config(QuantizeConfig(format="w8a8", bits=4))


def test_gptq_rejects_unsupported_bit_width() -> None:
    with pytest.raises(AftError, match="bit width"):
        validate_quant_config(QuantizeConfig(format="gptq", bits=16))
