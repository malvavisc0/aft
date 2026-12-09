"""Canonical chat-row normalization, validation, and tokenization."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Sequence

# CJK scripts: ideographs (Chinese/Mandarin, Japanese kanji), Japanese kana,
# Korean hangul. Any row containing these is dropped.
_CJK_RE = re.compile(
    "["
    "㐀-䶿"  # CJK Extension A
    "一-鿿"  # CJK Unified Ideographs
    "豈-﫿"  # Compatibility Ideographs
    "\U00020000-\U0002a6df"  # CJK Extension B
    "぀-ゟ"  # Hiragana
    "゠-ヿ"  # Katakana
    "가-힯"  # Hangul syllables
    "ᄀ-ᄿ"  # Hangul Jamo
    "]+"
)

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


class BadRow(ValueError):
    """A row violates the canonical schema (hard-fail)."""


def to_str(content: Any) -> str:
    """Coerce a message ``content`` to a string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)


def row_has_cjk(messages: Sequence[dict[str, Any]]) -> bool:
    """True if any message content/reasoning/tool arg contains CJK text."""
    for msg in messages:
        fields = [to_str(msg.get("content"))]
        for key in ("reasoning_content", "thinking"):
            if msg.get(key):
                fields.append(str(msg[key]))
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                fields.append(str(fn.get("name", "")))
                fields.append(to_str(fn.get("arguments", "")))
        if any(_CJK_RE.search(f) for f in fields):
            return True
    return False


def parse_lenient_json(text: str) -> Any:
    """Parse JSON, repairing lone backslashes (invalid escapes) if needed.

    Teacher-generated argument strings sometimes contain unescaped
    backslashes (regex ``\\d``, Windows paths). Valid JSON escapes are
    preserved; anything else becomes a literal backslash.
    """
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?![\\/bfnrtu"])', r"\\\\", text)
        return json.loads(repaired, strict=False)


def coerce_arguments(arguments: Any) -> dict[str, Any]:
    """Return ``tool_calls[*].function.arguments`` as a dict (hard-fail)."""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments.strip():
        try:
            parsed = parse_lenient_json(arguments)
        except json.JSONDecodeError as exc:
            raise BadRow(
                f"arguments is an unparseable JSON string: {arguments[:80]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise BadRow(
                "tool_calls[].function.arguments must decode to a dict; got"
                f" {type(parsed).__name__}."
            )
        return parsed
    raise BadRow(
        "tool_calls[].function.arguments must be a dict or JSON string; got"
        f" {type(arguments).__name__}."
    )


def canonicalize_tool_call(tc: Any, msg_index: int) -> dict[str, Any]:
    """Coerce one tool call; ``arguments`` becomes a dict."""
    if not isinstance(tc, dict):
        raise BadRow(f"message {msg_index}: tool call is not a dict: {tc!r}")
    fn = tc.get("function")
    if not isinstance(fn, dict):
        fn = {"name": tc.get("name"), "arguments": tc.get("arguments")}
    return {
        "id": str(tc["id"]) if tc.get("id") is not None else f"call_{msg_index}",
        "type": str(tc.get("type") or "function"),
        "function": {
            "name": str(fn.get("name", "")),
            "arguments": coerce_arguments(fn.get("arguments")),
        },
    }


def canonicalize_message(msg: Any, index: int) -> dict[str, Any]:
    """Coerce a raw message into the canonical dict shape."""
    if not isinstance(msg, dict):
        raise BadRow(f"message {index} is not a dict: {msg!r}")
    canonical: dict[str, Any] = {
        "role": msg.get("role"),
        "content": to_str(msg.get("content")),
    }
    if msg.get("role") == "assistant":
        reasoning = msg.get("reasoning_content")
        if reasoning is None:
            reasoning = msg.get("thinking")
        if reasoning is not None and str(reasoning).strip():
            canonical["reasoning_content"] = str(reasoning)
        if msg.get("tool_calls"):
            canonical["tool_calls"] = [
                canonicalize_tool_call(tc, index) for tc in msg["tool_calls"]
            ]
    elif msg.get("role") == "tool" and msg.get("tool_call_id"):
        canonical["tool_call_id"] = str(msg["tool_call_id"])
    return canonical


def _validate_role_sequence(messages: list[dict[str, Any]]) -> None:
    """Roles known; every tool message answered by an issued call; args dicts."""
    issued: set[str] = set()
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role not in VALID_ROLES:
            raise BadRow(f"message {i}: unknown role {role!r}")
        if role == "assistant":
            if not isinstance(msg.get("content"), str):
                raise BadRow(f"message {i}: assistant content must be a string")
            for j, tc in enumerate(msg.get("tool_calls", [])):
                fn = tc.get("function")
                if not isinstance(fn, dict) or not isinstance(
                    fn.get("arguments"), dict
                ):
                    raise BadRow(f"message {i} call {j}: arguments must be a dict.")
                issued.add(tc["id"])
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if not call_id or call_id not in issued:
                raise BadRow(
                    f"message {i}: tool message references unknown tool_call_id"
                    f" {call_id!r} (orphan or forwards-reference)."
                )


def _validate_final_message(messages: list[dict[str, Any]]) -> None:
    """The last message must be an assistant turn with content or a tool call."""
    if not messages:
        raise BadRow("empty message list")
    last = messages[-1]
    if last.get("role") != "assistant":
        raise BadRow(
            f"final message must be role 'assistant'; got {last.get('role')!r}."
        )
    if not last.get("content", "").strip() and not last.get("tool_calls"):
        raise BadRow("final assistant message must have content or tool_calls")


def validate_row(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate one canonical row; hard-fail on violation."""
    if not isinstance(messages, list):
        raise BadRow("messages must be a list")
    _validate_role_sequence(messages)
    _validate_final_message(messages)
    return messages


def render_row(tokenizer: Any, template: str, messages: Any, tools: Any) -> str:
    """Render a row with the chat template using the training render config."""
    return tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        chat_template=template,
        tokenize=False,
        enable_thinking=True,
        reasoning_effort="xhigh",
        tool_call_format="xml",
        add_generation_prompt=False,
    )


def count_tokens(tokenizer: Any, template: str, messages: Any, tools: Any) -> int:
    """Number of tokens a row occupies when rendered with the chat template."""
    rendered = render_row(tokenizer, template, messages, tools)
    return len(tokenizer(rendered)["input_ids"])


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row_sha(messages: Sequence[dict[str, Any]]) -> str:
    """SHA-256 over the canonical messages list (exact-duplicate key)."""
    return _sha(json.dumps(list(messages), sort_keys=True, ensure_ascii=False))
