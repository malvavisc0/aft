"""Unit tests for CLI parsing and rendered output helpers."""

from __future__ import annotations

import pytest
import typer

from aft.cli_common import parse_max_memory
from aft.cli_ui import print_recommendation
from aft.config import Recommendation
from aft.ui import console


def test_parse_max_memory() -> None:
    assert parse_max_memory("0=20GiB,cpu=60GiB") == {
        "0": "20GiB",
        "cpu": "60GiB",
    }
    assert parse_max_memory(None) is None
    with pytest.raises(typer.BadParameter):
        parse_max_memory("invalid")


def test_recommendation_command_uses_base_output_and_max_memory() -> None:
    rec = Recommendation(
        lora_rank=8,
        lora_alpha=16,
        max_seq_len=512,
        batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        epochs=3,
        max_memory={"0": "6GiB", "cpu": "24GiB"},
        reasoning=["tight"],
    )
    with console.capture() as capture:
        print_recommendation(rec, "org/model")
    output = capture.get()
    assert "--output ./models \\" in output
    assert "./models/<RUN_NAME>" not in output
    assert '--max-memory "0=6GiB,cpu=24GiB"' in output
