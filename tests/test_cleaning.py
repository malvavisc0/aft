"""Unit tests for aft.cleaning — dataset cleaning utilities."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest

from aft.cleaning import (
    CleanOptions,
    clean_dataset,
    flatten_row_to_text,
    parse_dataset_spec,
    resolve_dataset_split,
)
from tests.conftest import FakeDataset, FakeTokenizer, make_fake_dataset


def _clean(ds: FakeDataset, tokenizer: FakeTokenizer, **options: Any) -> FakeDataset:
    return cast(FakeDataset, clean_dataset(ds, tokenizer, CleanOptions(**options)))


class TestWhitespaceNormalization:
    def test_trailing_spaces_removed(self) -> None:
        ds = make_fake_dataset(["hello world   ", "test\n\n\n\nend"])
        result = _clean(ds, FakeTokenizer(), min_tokens=1)
        texts = result["text"]
        assert texts[0] == "hello world"
        assert "\n\n\n" not in texts[1]

    def test_triple_newlines_collapsed(self) -> None:
        result = _clean(
            make_fake_dataset(["a\n\n\n\n\n\nb"]), FakeTokenizer(), min_tokens=1
        )
        assert result["text"][0] == "a\n\nb"

    def test_leading_trailing_whitespace_stripped(self) -> None:
        result = _clean(make_fake_dataset(["  hello  "]), FakeTokenizer(), min_tokens=1)
        assert result["text"][0] == "hello"

    def test_trailing_tabs_removed(self) -> None:
        result = _clean(make_fake_dataset(["hello\t\t"]), FakeTokenizer(), min_tokens=1)
        assert result["text"][0] == "hello"


class TestSpecialCharFilter:
    def test_normal_text_passes(self) -> None:
        result = _clean(
            make_fake_dataset(["This is a normal sentence with words."]),
            FakeTokenizer(),
            max_special_ratio=0.3,
            min_tokens=1,
        )
        assert len(result) == 1

    def test_high_special_ratio_dropped(self) -> None:
        result = _clean(
            make_fake_dataset(["!@#$%^&*()_+!!!"]),
            FakeTokenizer(),
            max_special_ratio=0.3,
            min_tokens=1,
        )
        assert len(result) == 0

    def test_empty_text_dropped(self) -> None:
        result = _clean(make_fake_dataset([""]), FakeTokenizer(), min_tokens=1)
        assert len(result) == 0

    def test_mixed_text_filtered_correctly(self) -> None:
        # 50% special chars: 5/7 ≈ 0.71 > 0.3 → dropped
        result = _clean(
            make_fake_dataset(["ab!@#$%"]),
            FakeTokenizer(),
            max_special_ratio=0.3,
            min_tokens=1,
        )
        assert len(result) == 0


class TestTokenLengthFilter:
    def test_within_bounds_kept(self) -> None:
        result = _clean(
            make_fake_dataset(["hello world"]),
            FakeTokenizer(tokens_per_char=1),
            min_tokens=1,
            max_tokens=100,
        )
        assert len(result) == 1

    def test_too_short_dropped(self) -> None:
        result = _clean(
            make_fake_dataset(["hi"]),
            FakeTokenizer(tokens_per_char=1),
            min_tokens=10,
            max_tokens=100,
        )
        assert len(result) == 0

    def test_too_long_dropped(self) -> None:
        result = _clean(
            make_fake_dataset(["a" * 200]),
            FakeTokenizer(tokens_per_char=1),
            min_tokens=1,
            max_tokens=50,
        )
        assert len(result) == 0

    def test_boundary_exact_match(self) -> None:
        result = _clean(
            make_fake_dataset(["a" * 10]),
            FakeTokenizer(tokens_per_char=1),
            min_tokens=10,
            max_tokens=10,
        )
        assert len(result) == 1


class TestDeduplication:
    def test_duplicates_removed(self) -> None:
        texts = [
            "hello world test extra",
            "hello world test extra",
            "another text here ok",
        ]
        result = _clean(
            make_fake_dataset(texts), FakeTokenizer(), dedup=True, min_tokens=1
        )
        assert len(result) == 2
        assert result["text"][0] == "hello world test extra"
        assert result["text"][1] == "another text here ok"

    def test_all_unique_kept(self) -> None:
        ds = make_fake_dataset(["alpha text one", "beta text two", "gamma text three"])
        result = _clean(ds, FakeTokenizer(), dedup=True, min_tokens=1)
        assert len(result) == 3

    def test_dedup_deterministic(self) -> None:
        """After the hashlib fix, dedup should be deterministic across runs."""
        texts = ["same text here ok", "same text here ok", "different text here"]
        ds1 = make_fake_dataset(texts)
        ds2 = make_fake_dataset(texts)
        tokenizer = FakeTokenizer()
        r1 = _clean(ds1, tokenizer, dedup=True, min_tokens=1)
        r2 = _clean(ds2, tokenizer, dedup=True, min_tokens=1)
        assert r1["text"] == r2["text"]

    def test_dedup_disabled(self) -> None:
        ds = make_fake_dataset(["hello world test ok", "hello world test ok"])
        result = _clean(ds, FakeTokenizer(), dedup=False, min_tokens=1)
        assert len(result) == 2


class TestLanguageFilter:
    def test_english_kept(self) -> None:
        ds = make_fake_dataset(["This is an English sentence with several words."])
        result = _clean(ds, FakeTokenizer(), languages=["en"], min_tokens=1)
        assert len(result) == 1

    def test_non_matching_language_dropped(self) -> None:
        ds = make_fake_dataset(["This is an English sentence with several words."])
        result = _clean(ds, FakeTokenizer(), languages=["fr"], min_tokens=1)
        assert len(result) == 0


class TestCleanDatasetEdgeCases:
    def test_no_changes_needed(self) -> None:
        ds = make_fake_dataset(["Hello world, this is fine and long enough text."])
        result = _clean(ds, FakeTokenizer(), min_tokens=1)
        assert len(result) == 1

    def test_empty_dataset(self) -> None:
        result = clean_dataset(FakeDataset([]), FakeTokenizer(), CleanOptions())
        assert len(result) == 0

    def test_multiple_cleaning_steps_combined(self) -> None:
        ds = make_fake_dataset(
            [
                "Hello world this is a test sentence.",  # clean
                "!!!@@@",  # special chars → dropped
                "hi",  # too short → dropped
                "Hello world this is a test sentence.",  # duplicate
            ]
        )
        result = _clean(
            ds,
            FakeTokenizer(tokens_per_char=1),
            dedup=True,
            min_tokens=10,
            max_special_ratio=0.3,
        )
        assert len(result) == 1
        assert result["text"][0] == "Hello world this is a test sentence."


class TestFlattenRowToText:
    def test_preferred_flat_field_wins(self) -> None:
        row = {"text": "web doc", "content": "code here"}
        assert flatten_row_to_text(row, "text") == "web doc"

    def test_preferred_field_falls_back_when_absent(self) -> None:
        row = {"content": "def f(): pass"}
        assert flatten_row_to_text(row, "text") == "def f(): pass"

    def test_auto_flat_field_chain(self) -> None:
        assert flatten_row_to_text({"code": "x = 1"}) == "x = 1"
        assert flatten_row_to_text({"body": "doc"}) == "doc"

    def test_openai_messages_flattened(self) -> None:
        row = {
            "uuid": "abc",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ],
        }
        out = flatten_row_to_text(row)
        assert out is not None
        assert "user: hello" in out
        assert "assistant: hi there" in out

    def test_preferred_message_field(self) -> None:
        """Nemotron-Agentic shape: preferred field is the messages list."""
        row = {
            "uuid": "abc",
            "messages": [{"role": "system", "content": "be helpful"}],
            "tools": [],
        }
        assert flatten_row_to_text(row, "messages") == "system: be helpful"

    def test_sharegpt_from_value_shape(self) -> None:
        row = {
            "conversations": [
                {"from": "human", "value": "q"},
                {"from": "gpt", "value": "a"},
            ]
        }
        out = flatten_row_to_text(row)
        assert out is not None
        assert "human: q" in out
        assert "gpt: a" in out

    def test_content_as_block_list(self) -> None:
        """OpenAI multi-part content blocks are joined."""
        row = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "part1 "},
                        {"type": "text", "text": "part2"},
                    ],
                },
            ]
        }
        assert flatten_row_to_text(row) == "user: part1  part2"

    def test_returns_none_for_unsupported(self) -> None:
        assert flatten_row_to_text({"unrelated": 1}) is None

    def test_empty_messages_returns_none(self) -> None:
        assert flatten_row_to_text({"messages": []}) is None

    def test_preserves_tool_calls_and_reasoning(self) -> None:
        row = {
            "messages": [
                {
                    "role": "assistant",
                    "reasoning_content": "need the file",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "read", "arguments": {}}}
                    ],
                }
            ]
        }
        out = flatten_row_to_text(row)
        assert out is not None
        assert "need the file" in out
        assert '"name": "read"' in out

    def test_flattens_json_encoded_messages_column(self) -> None:
        import json

        messages = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
        row = {"messages": json.dumps(messages)}
        out = flatten_row_to_text(row)
        assert out is not None
        assert "assistant: answer" in out
        assert flatten_row_to_text(row, "messages") == out


class TestParseDatasetSpec:
    def test_plain_repo_defaults_to_train(self) -> None:
        assert parse_dataset_spec("nvidia/Nemotron-Agentic-v1") == (
            "nvidia/Nemotron-Agentic-v1",
            "train",
        )

    def test_repo_with_split(self) -> None:
        assert parse_dataset_spec("nvidia/Nemotron-Agentic-v1:interactive_agent") == (
            "nvidia/Nemotron-Agentic-v1",
            "interactive_agent",
        )

    def test_trailing_colon_without_split_falls_back(self) -> None:
        assert parse_dataset_spec("org/repo:") == ("org/repo:", "train")


class TestResolveDatasetSplit:
    def test_keeps_train_when_present(self) -> None:
        with patch("datasets.get_dataset_split_names", return_value=["train"]):
            assert resolve_dataset_split("org/repo") == "train"

    def test_falls_back_when_train_absent(self) -> None:
        # Nemotron-Agentic exposes named subsets, not "train".
        with patch(
            "datasets.get_dataset_split_names",
            return_value=["interactive_agent", "tool_calling"],
        ):
            assert (
                resolve_dataset_split("nvidia/Nemotron-Agentic-v1")
                == "interactive_agent"
            )

    def test_enumeration_failure_propagates(self) -> None:
        with (
            patch(
                "datasets.get_dataset_split_names",
                side_effect=ConnectionError("offline"),
            ),
            pytest.raises(ConnectionError),
        ):
            resolve_dataset_split("org/repo", "train")
