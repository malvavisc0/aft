"""Self-test proving the validators reject bad rows and B converts."""

from __future__ import annotations

from typing import Callable

from agentdata.converters import convert_b
from agentdata.normalize import BadRow, validate_row

_SYNTHETIC_B_ROW = {
    "trajectory correctness": "Correct",
    "trajectory": [
        {
            "role": "system",
            "content": (
                "You are a tool-augmented QA agent.\nYou are provided with"
                " function signatures within <tools></tools> XML tags:\n"
                '<tools>{"name": "search", "description": "Web search",'
                ' "parameters": {"type": "object", "properties": {}}}</tools>\n'
                "Call them well."
            ),
        },
        {"role": "user", "content": "Who wrote Die Weltbühne?"},
        {
            "role": "assistant",
            "content": (
                "<think>\nNeed to search for this.\n</think>\n\n"
                "<tool_calls_begin>\n"
                '<tool_call>{"name": "search", "arguments": {"query": ["Die'
                ' Weltbühne author"]}}</tool_call>\n'
                "</tool_calls_end>"
            ),
        },
        {
            "role": "user",
            "content": (
                "<tool_response>Carl von Ossietzky wrote for it.</tool_response>"
            ),
        },
        {
            "role": "assistant",
            "content": "<think>\nFound it.\n</think>\n\nCarl von Ossietzky.",
        },
    ],
}


def _self_test_b_conversion() -> None:
    """The B converter must produce a valid canonical row (regression)."""
    out = convert_b([_SYNTHETIC_B_ROW])
    if len(out) != 1:
        raise AssertionError(f"expected 1 row, got {len(out)}")
    row = out[0]
    validate_row(row["messages"])
    assert row["tools"] and row["tools"][0]["name"] == "search", row["tools"]
    system = row["messages"][0]["content"]
    assert '"name": "search"' not in system, system
    assistant = row["messages"][2]
    assert assistant["reasoning_content"] == "Need to search for this."
    assert assistant["content"] == ""
    assert assistant["tool_calls"][0]["function"]["arguments"] == {
        "query": ["Die Weltbühne author"]
    }
    tool = row["messages"][3]
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_1"
    assert "<tool_response>" not in tool["content"]


def _plant_bad_rows() -> list[tuple[str, Callable[[], None]]]:
    """Return (name, fn) pairs where fn() must raise BadRow."""

    def string_arguments() -> None:
        validate_row(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": '{"path": "a.py"}',
                            },
                        }
                    ],
                },
            ]
        )

    def orphan_tool() -> None:
        validate_row(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "tool",
                    "content": "not a call",
                    "tool_call_id": "call_missing",
                },
                {"role": "assistant", "content": "x"},
            ]
        )

    def unknown_role() -> None:
        validate_row(
            [
                {"role": "giraffe", "content": "moo"},
                {"role": "user", "content": "hi"},
            ]
        )

    return [
        ("string-arguments", string_arguments),
        ("orphan-tool-message", orphan_tool),
        ("unknown-role", unknown_role),
    ]


def run_self_test() -> int:
    """Prove the validators reject bad rows and the B converter works."""
    failures = 0
    for name, fn in _plant_bad_rows():
        try:
            fn()
        except BadRow as exc:
            print(f"  [ok] {name}: rejected ({exc})")
        except Exception as exc:  # noqa: BLE001 - harness reports any failure
            print(f"  [FAIL] {name}: raised {type(exc).__name__}: {exc}")
            failures += 1
        else:
            print(f"  [FAIL] {name}: validator accepted an invalid row")
            failures += 1
    try:
        _self_test_b_conversion()
        print("  [ok] b-conversion: synthetic row converts and validates")
    except Exception as exc:  # noqa: BLE001 - harness reports any failure
        print(f"  [FAIL] b-conversion: {type(exc).__name__}: {exc}")
        failures += 1
    if failures:
        print(f"\nSelf-test FAILED ({failures} failure(s))")
        return 1
    print("\nSelf-test PASSED")
    return 0
