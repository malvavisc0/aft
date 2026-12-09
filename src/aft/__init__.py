"""Aria Finetune — standalone fine-tuning and GPTQ quantization CLI."""

from aft.cli import app
from aft.version import __version__

__all__ = ["__version__", "app", "main"]


def main() -> None:
    """Entry point for the `aft` CLI."""
    app()
