"""`aft quantize` and `aft push` commands."""

from pathlib import Path
from typing import Annotated

import typer

from aft.cli_common import require_csv, resolve_quant_type
from aft.cli_ui import banner
from aft.config import QuantizeConfig
from aft.errors import AftError
from aft.ui import console


def quantize_cmd(
    merged_model: Annotated[
        Path, typer.Option("--model", help="Path to merged fp16 model directory.")
    ],
    output: Annotated[
        Path, typer.Option("--output", help="Output directory for quantized model.")
    ],
    quant_type: Annotated[
        str,
        typer.Option(
            "--quant-type",
            help="int4 (GPTQ W4A16), int8/w8a8 (W8A8 INT8 SmoothQuant),"
            " gptq-int8 (legacy weight-only), or fp8.",
        ),
    ] = "int8",
    group_size: Annotated[int, typer.Option(help="GPTQ group size.")] = 128,
    desc_act: Annotated[
        bool,
        typer.Option(
            "--desc-act/--no-desc-act",
            help="GPTQ activation order. Disables GPTQModel act_group_aware"
            " per-group scale protection; off by default.",
        ),
    ] = False,
    smoothing_strength: Annotated[
        float,
        typer.Option(
            "--smoothing-strength",
            help="SmoothQuant alpha (0-1) for W8A8 INT8.",
        ),
    ] = 0.8,
    ignore_layers: Annotated[
        str,
        typer.Option(
            "--ignore-layers",
            help="Comma-separated module names/regex excluded from W8A8 quantization.",
        ),
    ] = "lm_head",
    calibration: Annotated[
        str,
        typer.Option(
            help="Calibration source: 'fineweb-edu', 'starcoder' (gated,"
            " coding), 'nemotron-agentic' (agentic chat), a HF repo id,"
            " or a path to a JSONL file."
        ),
    ] = "fineweb-edu",
    n_calibration_samples: Annotated[
        int, typer.Option(help="Number of calibration samples.")
    ] = 512,
    calibration_seq_len: Annotated[
        int, typer.Option(help="Calibration sequence length.")
    ] = 2048,
    no_chat_template: Annotated[
        bool,
        typer.Option(
            "--no-chat-template",
            help="Calibrate on raw text instead of applying the model's chat template.",
        ),
    ] = False,
    enable_thinking: Annotated[
        bool,
        typer.Option("--enable-thinking/--no-enable-thinking"),
    ] = True,
    reasoning_effort: Annotated[
        str, typer.Option(help="Reasoning effort: xhigh, medium, or low.")
    ] = "xhigh",
    tool_call_format: Annotated[
        str, typer.Option(help="Tool call format: 'xml' (default) or 'json'.")
    ] = "xml",
    allow_partial_coverage: Annotated[
        bool,
        typer.Option(
            "--allow-partial-coverage",
            help="Permit layers to be left unquantized instead of failing.",
        ),
    ] = False,
    chat_template: Annotated[
        str | None,
        typer.Option(
            "--chat-template",
            help="Path to a local .jinja chat template used to render"
            " calibration texts (overrides the tokenizer's bundled one).",
        ),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option("--revision", help="Pin the model to a git revision."),
    ] = None,
    trust_remote_code: Annotated[
        bool, typer.Option(help="Allow loading models with custom code.")
    ] = False,
    token: Annotated[
        str | None,
        typer.Option("--token", help="HF API token. Falls back to HF_TOKEN."),
    ] = None,
) -> None:
    """Quantize an already-merged model (GPTQ, W8A8 INT8, or FP8)."""
    from aft.pipeline import quantize

    banner()

    q_bits, q_format, _, _ = resolve_quant_type(quant_type)

    cfg = QuantizeConfig(
        bits=q_bits,
        format=q_format,
        group_size=group_size,
        desc_act=desc_act,
        calibration_dataset=calibration,
        n_calibration_samples=n_calibration_samples,
        calibration_seq_len=calibration_seq_len,
        trust_remote_code=trust_remote_code,
        revision=revision,
        use_chat_template=not no_chat_template,
        chat_template=chat_template,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        tool_call_format=tool_call_format,
        strict_layer_coverage=not allow_partial_coverage,
        smoothing_strength=smoothing_strength,
        ignore_layers=require_csv(ignore_layers, option="--ignore-layers"),
    )
    try:
        quantize(merged_model, output, cfg, token=token)
    except AftError as exc:
        console.print(f"\n[red]✗ {exc}[/red]")
        raise typer.Exit(1) from exc


def push_cmd(
    model: Annotated[
        Path, typer.Option("--model", help="Local path to quantized model directory.")
    ],
    repo_id: Annotated[str, typer.Option("--repo-id", help="HuggingFace repo ID.")],
    private: Annotated[
        bool, typer.Option("--private", help="Create as private.")
    ] = False,
    token: Annotated[str | None, typer.Option("--token", help="HF API token.")] = None,
    message: Annotated[
        str, typer.Option("--message", help="Commit message.")
    ] = "Upload quantized model",
) -> None:
    """Publish a quantized model to HuggingFace Hub."""
    from huggingface_hub.errors import HfHubHTTPError
    from rich.panel import Panel

    from aft.pipeline import push_to_hub

    banner()

    if not model.exists():
        console.print(f"[red]Model directory not found: {model}[/red]")
        raise typer.Exit(1)

    try:
        url = push_to_hub(
            model_path=model,
            repo_id=repo_id,
            private=private,
            token=token,
            commit_message=message,
        )
    except (AftError, HfHubHTTPError, OSError) as exc:
        console.print(f"\n[red]✗ Push failed: {exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(
        Panel(
            f"[bold green]{url}[/bold green]",
            title="[bold]📦 Published to HuggingFace Hub[/bold]",
            border_style="green",
            expand=False,
        )
    )
