"""Unit tests for aft.calibration — calibration sample loading and rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from aft.calibration import (
    apply_chat_template_override,
    get_calibration_data,
)
from aft.config import QuantizeConfig
from aft.errors import AftError


class _FakeTokenizer:
    def __init__(self, chat_template: str | None = "template") -> None:
        self.chat_template = chat_template
        self.seen_texts: list[str] = []
        self.template_calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
        self.template_calls.append({"messages": messages, **kwargs})
        if isinstance(messages, list) and messages and "role" in messages[0]:
            return "RENDERED:" + messages[-1]["content"]
        return "RENDERED:" + str(messages)

    def __call__(self, text: str, **kwargs: Any) -> dict[str, torch.Tensor]:
        self.seen_texts.append(text)
        max_length = int(kwargs["max_length"])
        tokens = [ord(c) for c in text[:max_length]]
        size = max(1, len(tokens))
        return {
            "input_ids": torch.tensor([tokens or [0]], dtype=torch.long),
            "attention_mask": torch.ones((1, size), dtype=torch.long),
        }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def _cfg(
    source: str,
    *,
    n_samples: int = 1,
    seq_len: int = 256,
    use_chat_template: bool = False,
    **overrides: Any,
) -> QuantizeConfig:
    return QuantizeConfig(
        calibration_dataset=source,
        n_calibration_samples=n_samples,
        calibration_seq_len=seq_len,
        use_chat_template=use_chat_template,
        **overrides,
    )


class TestJsonlCalibration:
    def test_respects_n_samples_and_filters_short_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "calib.jsonl"
        _write_jsonl(
            path,
            [
                {"text": "too short"},
                {"text": "A" * 150},
                {"text": "B" * 150},
                {"text": "C" * 150},
            ],
        )
        tok = _FakeTokenizer(chat_template=None)
        config = _cfg(str(path), n_samples=2, seq_len=128)
        samples = get_calibration_data(tok, config)
        assert len(samples) == 2
        assert tok.seen_texts == ["A" * 150, "B" * 150]

    def test_rejects_directory_path(self, tmp_path: Path) -> None:
        tok = _FakeTokenizer(chat_template=None)
        with pytest.raises(AftError, match="not a file"):
            get_calibration_data(tok, _cfg(str(tmp_path)))

    def test_flattens_double_encoded_messages(self, tmp_path: Path) -> None:
        path = tmp_path / "agent.jsonl"
        messages = [
            {"role": "user", "content": "find the file"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "need to inspect",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "read", "arguments": {}}}
                ],
            },
        ]
        _write_jsonl(path, [{"messages": json.dumps(messages)}])
        tok = _FakeTokenizer(chat_template=None)
        get_calibration_data(tok, _cfg(str(path)))
        assert "need to inspect" in tok.seen_texts[0]
        assert '"name": "read"' in tok.seen_texts[0]


class TestTokenThreading:
    def test_hf_dataset_receives_explicit_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import datasets as hf_datasets

        captured: dict[str, Any] = {}

        def fake_load_dataset(dataset_name: str, **kwargs: Any) -> list[dict[str, Any]]:
            captured.update(kwargs, dataset_name=dataset_name)
            return [{"text": "X" * 200}]

        monkeypatch.setattr(
            "aft.calibration.resolve_dataset_split", lambda *_a, **_k: "train"
        )
        monkeypatch.setattr(hf_datasets, "load_dataset", fake_load_dataset)
        tok = _FakeTokenizer(chat_template=None)
        get_calibration_data(
            tok, _cfg("org/private-ds", seq_len=128), token="hf_secret"
        )
        assert captured["token"] == "hf_secret"
        assert captured["dataset_name"] == "org/private-ds"


class TestChatTemplateHandling:
    def test_missing_template_raises_instead_of_falling_back(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "calib.jsonl"
        _write_jsonl(path, [{"text": "A" * 200}])
        tok = _FakeTokenizer(chat_template=None)
        with pytest.raises(AftError, match="no chat_template"):
            get_calibration_data(
                tok, _cfg(str(path), seq_len=128, use_chat_template=True)
            )

    def test_structured_messages_rendered_with_tools_and_kwargs(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "agent.jsonl"
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "read a file"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {"name": "read", "arguments": {"path": "a.py"}},
                    }
                ],
            },
            {"role": "tool", "content": "contents", "tool_call_id": "c1"},
        ]
        tools = [{"type": "function", "function": {"name": "read"}}]
        _write_jsonl(path, [{"messages": messages, "tools": tools}])
        tok = _FakeTokenizer()
        config = _cfg(
            str(path),
            seq_len=512,
            use_chat_template=True,
            enable_thinking=False,
            reasoning_effort="low",
            tool_call_format="json",
        )
        get_calibration_data(tok, config)
        call = tok.template_calls[0]
        assert call["messages"][0]["role"] == "system"
        assert call["messages"][2]["tool_calls"][0]["function"]["arguments"] == {
            "path": "a.py"
        }
        assert call["tools"] == tools
        assert call["add_generation_prompt"] is False
        assert call["enable_thinking"] is False
        assert call["reasoning_effort"] == "low"
        assert call["tool_call_format"] == "json"

    def test_override_updates_tokenizer_and_processor(self, tmp_path: Path) -> None:
        template = tmp_path / "template.jinja"
        template.write_text("{{ messages }}")

        class _Processor:
            tokenizer: _FakeTokenizer | None = None
            chat_template = "stale"

        tokenizer = _FakeTokenizer(chat_template="stale")
        processor = _Processor()
        processor.tokenizer = tokenizer
        apply_chat_template_override(tokenizer, str(template), processor)
        assert tokenizer.chat_template == "{{ messages }}"
        assert processor.chat_template == "{{ messages }}"
