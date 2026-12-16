"""Shared CLI argument parsing and validation."""

import typer

from aft.ui import console

#: Maps `--quant-type` to (bits, format, label, output subdirectory).
_QUANT_TYPES: dict[str, tuple[int, str, str, str]] = {
    "int4": (4, "gptq", "GPTQ Int4", "gptq-int4"),
    "int8": (8, "w8a8", "W8A8 Int8 (SmoothQuant)", "w8a8-int8"),
    "w8a8": (8, "w8a8", "W8A8 Int8 (SmoothQuant)", "w8a8-int8"),
    "gptq-int8": (8, "gptq", "GPTQ Int8", "gptq-int8"),
    "fp8": (8, "fp8", "FP8", "fp8"),
}


def parse_csv(value: str | None) -> list[str] | None:
    """Split a comma-separated CLI string into a clean list, or ``None``."""
    if not value:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def require_csv(value: str, *, option: str) -> list[str]:
    """Parse a required comma-separated option, rejecting empty input."""
    items = parse_csv(value)
    if items is None:
        raise typer.BadParameter(f"{option} must name at least one value.")
    return items


def parse_max_memory(value: str | None) -> dict[str, str] | None:
    """Parse ``device=size,...`` into HuggingFace's ``max_memory`` dict."""
    items = parse_csv(value)
    if items is None:
        return None
    result: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise typer.BadParameter(
                f"--max-memory expects 'device=size,...'; got {item!r}."
            )
        device, size = (part.strip() for part in item.split("=", 1))
        if not device or not size:
            raise typer.BadParameter(
                f"--max-memory expects non-empty device and size; got {item!r}."
            )
        result[device] = size
    return result


def resolve_quant_type(quant_type: str) -> tuple[int, str, str, str]:
    """Validate `--quant-type` instead of silently falling back to Int4."""
    try:
        return _QUANT_TYPES[quant_type.lower()]
    except KeyError as exc:
        console.print(
            f"[red]Unknown --quant-type '{quant_type}'."
            f" Valid options: {', '.join(_QUANT_TYPES)}[/red]"
        )
        raise typer.Exit(1) from exc
