"""Isolated llm-compressor worker for W8A8 INT8 + SmoothQuant.

Runs inside `backends/w8a8/.venv` (llm-compressor pins torch/transformers
below the training stack). Invoked by `aft.w8a8.quantize_w8a8`; not a public
entry point.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from compressed_tensors.utils.match import is_match
from datasets import load_from_disk
from llmcompressor.entrypoints.oneshot import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="W8A8 INT8 + SmoothQuant worker.")
    parser.add_argument("--model", required=True, help="Local merged model dir.")
    parser.add_argument("--output", required=True, help="Artifact output dir.")
    parser.add_argument(
        "--calibration", required=True, help="Saved tokenized calibration dataset."
    )
    parser.add_argument("--manifest", required=True, help="Coverage/version manifest.")
    parser.add_argument("--smoothing-strength", type=float, required=True)
    parser.add_argument("--max-seq-length", type=int, required=True)
    parser.add_argument("--ignore-layers", required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--allow-partial-coverage", action="store_true")
    return parser.parse_args(argv)


def _ignored_layers(value: str) -> list[str]:
    layers = [part.strip() for part in value.split(",") if part.strip()]
    if not layers:
        raise SystemExit("--ignore-layers must name at least one module or regex")
    return layers


def _coverage(model: torch.nn.Module, ignore: list[str]) -> tuple[list[str], list[str]]:
    """Return (quantized, unquantized) targeted Linear modules."""
    quantized: list[str] = []
    remaining: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if not is_match(name, module, "Linear", ignore):
            continue
        if hasattr(module, "weight_scale"):
            quantized.append(name)
        else:
            remaining.append(name)
    return quantized, remaining


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ignore = _ignored_layers(args.ignore_layers)
    dataset = load_from_disk(args.calibration)
    output = Path(args.output)
    started = time.monotonic()

    recipe = [
        SmoothQuantModifier(
            smoothing_strength=args.smoothing_strength,
            ignore=ignore,
        ),
        GPTQModifier(targets="Linear", scheme="W8A8", ignore=ignore),
    ]
    model = oneshot(
        model=args.model,
        tokenizer=args.model,
        recipe=recipe,
        dataset=dataset,
        num_calibration_samples=len(dataset),
        max_seq_length=args.max_seq_length,
        shuffle_calibration_samples=False,
        output_dir=str(output),
        save_compressed=True,
        trust_remote_code_model=args.trust_remote_code,
    )

    quantized, remaining = _coverage(model, ignore)
    manifest = {
        "backend": "llmcompressor",
        "llmcompressor": importlib.metadata.version("llmcompressor"),
        "compressed_tensors": importlib.metadata.version("compressed-tensors"),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "device": str(next(model.parameters()).device),
        "recipe": {
            "scheme": "W8A8",
            "smoothing_strength": args.smoothing_strength,
            "ignore": ignore,
            "max_seq_length": args.max_seq_length,
            "num_calibration_samples": len(dataset),
        },
        "coverage": {
            "quantized": len(quantized),
            "unquantized": len(remaining),
            "unquantized_modules": remaining,
        },
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"W8A8 coverage: {len(quantized)} quantized, {len(remaining)} unquantized")
    if remaining:
        print("Unquantized targeted modules:")
        for name in remaining:
            print(f"  {name}")
        if not args.allow_partial_coverage:
            print("Failing: pass --allow-partial-coverage to permit this.")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
