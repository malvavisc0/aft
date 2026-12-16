"""`aft run` command — QLoRA SFT → merge → quantize."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import typer

from aft.cli_common import (
    parse_csv,
    parse_max_memory,
    require_csv,
    resolve_quant_type,
)
from aft.cli_ui import banner, print_pipeline_summary, step_bar
from aft.config import LORA_ALPHA_MULTIPLIER, QuantizeConfig, TrainConfig
from aft.errors import AftError
from aft.resume import (
    RunPaths,
    adapter_complete,
    verify_resume_compatibility,
    verify_run_record,
)
from aft.ui import console


def _phase_sft(skip_finetune: bool, adapter_dir: Path, cfg: TrainConfig) -> None:
    """Run SFT, or validate and report reuse of an existing adapter."""
    from aft.pipeline import train

    if not skip_finetune:
        train(cfg)
    elif not adapter_complete(adapter_dir):
        console.print(
            f"[red]✗ --skip-finetune set but adapter not found or incomplete:"
            f" {adapter_dir}[/red]"
        )
        raise typer.Exit(1)
    else:
        console.print(
            f"[yellow]⚠ Skipping SFT — using existing adapter: {adapter_dir}[/yellow]"
        )


@dataclass(frozen=True)
class _ResumeContext:
    paths: RunPaths
    quant_cfg: QuantizeConfig


@dataclass(frozen=True)
class _RunPlan:
    paths: RunPaths
    train: TrainConfig
    quant: QuantizeConfig
    base_model: str
    label: str
    trust_remote_code: bool
    revision: str | None
    skip_finetune: bool
    merged_exists: bool
    skip_quantize: bool


@dataclass(frozen=True)
class _BaseOnlyPlan:
    model: str
    output: Path
    quant_cfg: QuantizeConfig
    label: str


def _resume_skips(resume: bool, ctx: _ResumeContext) -> tuple[bool, bool, bool]:
    """Report which phases an existing output directory lets us skip."""
    if not resume:
        return False, False, False

    verify_resume_compatibility(
        ctx.paths.quantized,
        ctx.quant_cfg,
        expected_source=str(ctx.paths.merged),
    )
    skip_finetune = adapter_complete(ctx.paths.adapter)
    if skip_finetune:
        console.print("[yellow]⚠ Resume: adapter exists → skipping training[/yellow]")

    merged_exists = any(ctx.paths.merged.glob("*.safetensors"))
    if merged_exists:
        console.print("[yellow]⚠ Resume: merged model exists → skipping merge[/yellow]")

    skip_quantize = any(ctx.paths.quantized.glob("*.safetensors"))
    if skip_quantize:
        console.print(
            "[yellow]⚠ Resume: quantized model exists → skipping quantize[/yellow]"
        )
    return skip_finetune, merged_exists, skip_quantize


def _run_base_model_only(plan: _BaseOnlyPlan) -> None:
    """Quantize the base model directly, skipping SFT and merge."""
    from aft.pipeline import quantize

    console.print(
        "[yellow]⚠ --base-model-only: quantizing the base model"
        " directly, skipping SFT and merge.[/yellow]"
    )
    step_bar(0, [plan.label])
    try:
        quantize(plan.model, plan.output, plan.quant_cfg)
    except AftError as exc:
        console.print(f"\n[red]✗ {exc}[/red]")
        raise typer.Exit(1) from exc
    step_bar(1, [plan.label])
    console.print(f"[bold green]✓ {plan.label} → {plan.output}[/bold green]")


def _execute_pipeline(plan: _RunPlan) -> None:
    """Run SFT → merge → quantize, honoring skip flags."""
    steps = ["QLoRA SFT", "Merge LoRA", plan.label]
    try:
        step_bar(0, steps)
        _phase_sft(plan.skip_finetune, plan.paths.adapter, plan.train)

        step_bar(1, steps)
        if plan.merged_exists:
            console.print(
                f"[yellow]⚠ Skipping merge — using existing:"
                f" {plan.paths.merged}[/yellow]"
            )
        else:
            from aft.pipeline import merge_adapter

            merge_adapter(
                plan.base_model,
                plan.paths.adapter,
                plan.paths.merged,
                trust_remote_code=plan.trust_remote_code,
                revision=plan.revision,
                chat_template=plan.train.chat_template,
            )

        if plan.skip_quantize:
            console.print(
                f"[yellow]⚠ Skipping quantization. Merged model:"
                f" {plan.paths.merged}[/yellow]"
            )
            return

        from aft.pipeline import quantize

        step_bar(2, steps)
        quantize(plan.paths.merged, plan.paths.quantized, plan.quant)
        step_bar(len(steps), steps)
    except AftError as exc:
        console.print(f"\n[red]✗ {exc}[/red]")
        raise typer.Exit(1) from exc

    print_pipeline_summary(
        plan.label, plan.paths.adapter, plan.paths.merged, plan.paths.quantized
    )


def run_cmd(
    model: Annotated[
        str, typer.Option("--model", help="Base model HF repo ID or local directory.")
    ],
    dataset: Annotated[
        str,
        typer.Option(
            "--dataset",
            help="HF dataset repo ID(s), comma-separated. Append ':split'"
            " to pick a named subset (e.g."
            " nvidia/Nemotron-Agentic-v1:interactive_agent).",
        ),
    ],
    run_name: Annotated[
        str, typer.Option("--run-name", help="Run name for output subdirectory.")
    ],
    output: Annotated[
        Path, typer.Option("--output", help="Base output directory.")
    ] = Path("./models"),
    lora_rank: Annotated[int, typer.Option(help="LoRA rank.")] = 32,
    lora_alpha: Annotated[
        int | None, typer.Option(help="LoRA alpha. Defaults to 2x lora_rank.")
    ] = None,
    lora_dropout: Annotated[float, typer.Option(help="LoRA dropout rate.")] = 0.05,
    max_seq_len: Annotated[int, typer.Option(help="Max sequence length.")] = 2048,
    epochs: Annotated[int, typer.Option(help="Training epochs.")] = 1,
    batch_size: Annotated[int, typer.Option(help="Per-device batch size.")] = 2,
    grad_accum: Annotated[int, typer.Option(help="Gradient accumulation steps.")] = 8,
    learning_rate: Annotated[float, typer.Option(help="Learning rate.")] = 2e-4,
    max_memory: Annotated[
        str | None,
        typer.Option(
            "--max-memory",
            help="Per-device memory caps, e.g. '0=20GiB,cpu=60GiB'.",
        ),
    ] = None,
    max_samples: Annotated[
        int | None, typer.Option(help="Limit dataset samples.")
    ] = None,
    clean: Annotated[bool, typer.Option("--clean", help="Enable cleaning.")] = False,
    dedup: Annotated[bool, typer.Option("--dedup", help="Remove duplicates.")] = False,
    min_tokens: Annotated[int, typer.Option("--min-tokens")] = 10,
    max_tokens: Annotated[int | None, typer.Option("--max-tokens")] = None,
    languages: Annotated[
        str | None, typer.Option("--languages", help="Comma-separated lang codes.")
    ] = None,
    max_special_ratio: Annotated[float, typer.Option("--max-special-ratio")] = 0.3,
    skip_finetune: Annotated[
        bool, typer.Option("--skip-finetune", help="Skip SFT, go to merge + quantize.")
    ] = False,
    skip_quantize: Annotated[
        bool, typer.Option("--skip-quantize", help="Stop after merge.")
    ] = False,
    quant_type: Annotated[
        str,
        typer.Option(
            "--quant-type",
            help="int4 (GPTQ W4A16), int8/w8a8 (W8A8 INT8 SmoothQuant),"
            " gptq-int8 (legacy weight-only), or fp8.",
        ),
    ] = "int8",
    gptq_group_size: Annotated[int, typer.Option(help="GPTQ group size.")] = 128,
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
    calibration_samples: Annotated[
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
    target_modules: Annotated[
        str | None,
        typer.Option(
            "--target-modules",
            help="Comma-separated LoRA target module names. Auto-detected"
            " from the model when omitted.",
        ),
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            help="Dataset format: 'text' (default, backwards-compatible) or"
            " 'messages' (structured chat with tool_calls/reasoning).",
        ),
    ] = "text",
    mask_strategy: Annotated[
        str,
        typer.Option(
            "--mask-strategy",
            help="Label masking for --format messages: 'full' (label every"
            " assistant span) or 'cumulative' (label only the final span).",
        ),
    ] = "full",
    chat_template: Annotated[
        str | None,
        typer.Option(
            "--chat-template",
            help="Path to the local v22 chat template .jinja (required for"
            " --format messages; overrides the tokenizer's bundled one).",
        ),
    ] = None,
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
    revision: Annotated[
        str | None,
        typer.Option("--revision", help="Pin the base model to a git revision."),
    ] = None,
    trust_remote_code: Annotated[
        bool, typer.Option(help="Allow loading models with custom code.")
    ] = False,
    base_model_only: Annotated[
        bool,
        typer.Option(
            "--base-model-only",
            help="Quantize the base model directly — no SFT, no adapter, no merge.",
        ),
    ] = False,
    resume: Annotated[
        bool, typer.Option("--resume", help="Skip phases whose output exists.")
    ] = False,
) -> None:
    """Full pipeline: QLoRA SFT → merge LoRA → quantize."""
    banner()

    q_bits, q_format, q_label, q_dir_name = resolve_quant_type(quant_type)

    dataset_ids = require_csv(dataset, option="--dataset")
    lang_list = parse_csv(languages)
    target_module_list = parse_csv(target_modules)
    max_memory_map = parse_max_memory(max_memory)

    base_dir = output / run_name
    adapter_dir = base_dir / "adapter"
    merged_dir = base_dir / "merged"
    quantized_dir = base_dir / q_dir_name

    quant_cfg = QuantizeConfig(
        bits=q_bits,
        format=q_format,
        group_size=gptq_group_size,
        desc_act=desc_act,
        calibration_dataset=calibration,
        n_calibration_samples=calibration_samples,
        calibration_seq_len=calibration_seq_len,
        trust_remote_code=trust_remote_code,
        revision=revision,
        use_chat_template=not no_chat_template,
        chat_template=chat_template,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        tool_call_format=tool_call_format,
        smoothing_strength=smoothing_strength,
        ignore_layers=require_csv(ignore_layers, option="--ignore-layers"),
    )

    paths = RunPaths(adapter=adapter_dir, merged=merged_dir, quantized=quantized_dir)

    if base_model_only:
        _run_base_model_only(
            _BaseOnlyPlan(
                model=model,
                output=quantized_dir,
                quant_cfg=quant_cfg,
                label=q_label,
            )
        )
        return

    cfg = TrainConfig(
        base_model=model,
        datasets=dataset_ids,
        run_name=run_name,
        output_dir=str(base_dir),
        lora_rank=lora_rank,
        lora_alpha=(
            lora_alpha if lora_alpha is not None else lora_rank * LORA_ALPHA_MULTIPLIER
        ),
        lora_dropout=lora_dropout,
        max_seq_len=max_seq_len,
        num_epochs=epochs,
        per_device_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        max_samples=max_samples,
        max_memory=max_memory_map,
        clean=clean,
        dedup=dedup,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        languages=lang_list,
        max_special_ratio=max_special_ratio,
        trust_remote_code=trust_remote_code,
        revision=revision,
        target_modules=target_module_list,
        format=format,
        mask_strategy=mask_strategy,
        chat_template=chat_template,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        tool_call_format=tool_call_format,
    )

    verify_run_record(
        paths,
        {"train": asdict(cfg), "quantization": asdict(quant_cfg)},
        resume=resume,
    )
    ctx = _ResumeContext(paths=paths, quant_cfg=quant_cfg)
    resume_finetune, merged_exists, resume_quantize = _resume_skips(resume, ctx)
    _execute_pipeline(
        _RunPlan(
            paths=paths,
            train=cfg,
            quant=quant_cfg,
            base_model=model,
            label=q_label,
            trust_remote_code=trust_remote_code,
            revision=revision,
            skip_finetune=skip_finetune or resume_finetune,
            merged_exists=merged_exists,
            skip_quantize=skip_quantize or resume_quantize,
        )
    )
