"""Per-source converters to the canonical chat-row schema."""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from typing import Any, Sequence

from agentdata.normalize import (
    BadRow,
    canonicalize_message,
    coerce_arguments,
)


def convert_a(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group cumulative rows into full trajectories; args string→dict.

    Each trajectory appears several times with growing prefixes; keep the
    longest step per ``source_trajectory_id`` (it contains the whole prefix
    by construction). ``seed-authoring`` trajectories are dropped: they are
    meta data-authoring work, not coding-agent behavior.
    """
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_id[str(r["source_trajectory_id"])].append(r)

    out: list[dict[str, Any]] = []
    dropped = 0
    for tid, group in by_id.items():
        best = max(group, key=lambda r: len(r["messages"]))
        if best.get("category") == "seed-authoring":
            continue
        try:
            messages = [
                canonicalize_message(m, i) for i, m in enumerate(best["messages"])
            ]
        except BadRow:
            dropped += 1
            continue
        out.append({"messages": messages, "tools": [], "trajectory_id": tid})
    if dropped:
        print(f"[A] dropped {dropped} trajectories that failed canonicalization")
    return out


_B_THINK_RE = re.compile(r"<think>\n?(.*?)\n?</think>\n*", re.DOTALL)
_B_CALLS_BLOCK_RE = re.compile(
    r"<tool_calls_begin>\n?(.*?)\n?</tool_calls_end>", re.DOTALL
)
_B_TOOL_CALL_RE = re.compile(r"<tool_call>\n?(.*?)\n?</tool_call>", re.DOTALL)
_B_TOOLS_BLOCK_RE = re.compile(r"<tools>\n?(.*?)\n?</tools>", re.DOTALL)


def _parse_json_objects(block: str) -> list[dict[str, Any]]:
    """Parse consecutive JSON objects from a text block (newline-agnostic)."""
    decoder = json.JSONDecoder()
    tools: list[dict[str, Any]] = []
    idx = 0
    while idx < len(block):
        while idx < len(block) and block[idx] != "{":
            idx += 1
        if idx >= len(block):
            break
        try:
            obj, end = decoder.raw_decode(block, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            tools.append(obj)
        idx = end
    return tools


def _extract_b_tool_defs(system_text: str) -> tuple[list[dict[str, Any]], str]:
    """Extract tool defs from a B system message's real ``<tools>`` block.

    The system prompt *documents* the format with an empty ``<tools></tools>``
    mention before the actual block; pick the first block that yields at
    least one JSON object. Returns ``(tools, text_without_block)``.
    """
    for match in _B_TOOLS_BLOCK_RE.finditer(system_text):
        tools = _parse_json_objects(match.group(1))
        if tools:
            stripped = system_text[: match.start()] + system_text[match.end() :]
            return tools, re.sub(r"\n{3,}", "\n\n", stripped).strip()
    return [], system_text


def _split_b_assistant(text: str) -> tuple[str, str, list[tuple[str, dict[str, Any]]]]:
    """Split a B assistant turn into (reasoning, content, parsed tool calls).

    B format: ``<think>…</think>`` followed by an optional
    ``<tool_calls_begin><tool_call>{JSON}</tool_call></tool_calls_end>``
    block. Both wrappers are stripped from the content.
    """
    reasoning = ""
    think = _B_THINK_RE.search(text)
    if think:
        reasoning = think.group(1).strip()
        text = text[: think.start()] + text[think.end() :]
    calls: list[tuple[str, dict[str, Any]]] = []
    block = _B_CALLS_BLOCK_RE.search(text)
    if block:
        for payload in _B_TOOL_CALL_RE.findall(block.group(1)):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and "name" in parsed:
                args = coerce_arguments(parsed.get("arguments", {}))
                calls.append((str(parsed["name"]), args))
        text = text[: block.start()] + text[block.end() :]
    return reasoning, text.strip(), calls


def _strip_tool_response(text: str) -> str:
    """Remove the literal <tool_response>…</tool_response> wrapper from B."""
    text = text.strip()
    if text.startswith("<tool_response>"):
        text = text[len("<tool_response>") :]
        if text.endswith("</tool_response>"):
            text = text[: -len("</tool_response>")]
    return text.strip()


def _convert_b_row(r: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert one B trajectory; ``None`` when it has 0 tool calls."""
    counter = itertools.count(1)
    pending: list[str] = []
    messages: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    n_calls = 0
    for m in r["trajectory"]:
        role = m.get("role")
        content = str(m.get("content", ""))
        if role == "system":
            tools, stripped = _extract_b_tool_defs(content)
            messages.append({"role": "system", "content": stripped})
        elif role == "user":
            if "<tool_response>" in content:
                call_id = pending.pop(0) if pending else f"call_{next(counter)}"
                messages.append(
                    {
                        "role": "tool",
                        "content": _strip_tool_response(content),
                        "tool_call_id": call_id,
                    }
                )
            else:
                messages.append({"role": "user", "content": content})
        elif role == "assistant":
            reasoning, text, calls = _split_b_assistant(content)
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = []
                for name, args in calls:
                    call_id = f"call_{next(counter)}"
                    pending.append(call_id)
                    msg["tool_calls"].append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    )
                n_calls += len(calls)
            messages.append(msg)
    if n_calls == 0:
        return None
    return {
        "messages": messages,
        "tools": tools,
        "trajectory_id": f"openseeker-{idx}",
    }


def convert_b(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse thinking/tools/tool-responses; drop rows with 0 tool calls."""
    out: list[dict[str, Any]] = []
    dropped = 0
    for idx, r in enumerate(rows):
        try:
            row = _convert_b_row(r, idx)
        except BadRow:
            dropped += 1
            continue
        if row is not None:
            out.append(row)
    if dropped:
        print(f"[B] dropped {dropped} rows that failed canonicalization")
    return out


def convert_c(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse the JSON-string messages (quality filter happens in the loader)."""
    out: list[dict[str, Any]] = []
    dropped = 0
    for i, r in enumerate(rows):
        try:
            messages = [
                canonicalize_message(m, j)
                for j, m in enumerate(json.loads(r["messages"]))
            ]
        except (BadRow, json.JSONDecodeError):
            dropped += 1
            continue
        out.append(
            {
                "messages": messages,
                "tools": [],
                "trajectory_id": r.get("source_row_hash") or f"fable5-{i}",
            }
        )
    if dropped:
        print(f"[C] dropped {dropped} rows that failed canonicalization")
    return out


_MIN_COMPLETION_CHARS = 30


def convert_d(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map prompt/completion → single-turn messages; drop degenerate rows."""
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        prompt, completion = str(r["prompt"]).strip(), str(r["completion"]).strip()
        if not prompt or len(completion) < _MIN_COMPLETION_CHARS:
            continue
        out.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ],
                "tools": [],
                "trajectory_id": f"humanizer-{i}",
            }
        )
    return out
