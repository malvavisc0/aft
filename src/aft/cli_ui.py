"""Rich-console rendering helpers shared by CLI commands."""

import platform
from pathlib import Path

from rich import box
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from aft.config import ModelInfo, Recommendation
from aft.recommend import HardwareInfo
from aft.ui import console
from aft.version import __version__


def banner() -> None:
    """Print the CLI header."""
    logo = "[bold cyan]  ╔═╗╔═╗╔╦╗\n  ╠═╣╠╣  ║ \n  ╩ ╩╚   ╩ [/bold cyan]"
    console.print(logo)
    console.print(
        f"  [dim]v{__version__}[/dim] [dim]│[/dim]"
        " [bold green]QLoRA fine-tuning[/bold green]"
        " [dim]→[/dim] [bold magenta]GPTQ quantization[/bold magenta]"
    )
    console.print()


def step_bar(active: int, steps: list[str]) -> None:
    """Render a pipeline step indicator."""
    parts: list[str] = []
    for i, step in enumerate(steps):
        if i < active:
            parts.append(f"[bold green]●[/bold green] [green]{step}[/green]")
        elif i == active:
            parts.append(
                f"[bold yellow]●[/bold yellow] [bold yellow]{step}[/bold yellow]"
            )
        else:
            parts.append(f"[dim]○ {step}[/dim]")
    console.print("    ".join(parts))
    console.print()


def print_hardware(hardware: HardwareInfo) -> None:
    """Print detected GPUs, RAM, and BF16 support."""
    console.print("  [bold cyan]⚡ Hardware[/bold cyan]")
    if hardware.gpus:
        for i, gpu in enumerate(hardware.gpus):
            label = "GPU " if len(hardware.gpus) == 1 else f"GPU {i}"
            gpu_str = f"{gpu.name} [dim]({gpu.vram_mib / 1024:.1f} GiB)[/dim]"
            console.print(
                f"    [bold cyan]{label}[/bold cyan] [green]{gpu_str}[/green]"
            )
        if len(hardware.gpus) > 1:
            console.print(
                f"    [bold cyan]Total VRAM[/bold cyan]  "
                f"[green]{hardware.total_vram_mib / 1024:.1f} GiB across"
                f" {len(hardware.gpus)} GPUs[/green]"
            )
    else:
        console.print("    [bold cyan]GPU[/bold cyan]  [red]None detected[/red]")

    ram_str = (
        f"{hardware.ram_mib / 1024:.1f} GiB"
        if hardware.ram_mib is not None
        else "[red]undetectable[/red]"
    )
    bf16_str = "[green]✓[/green]" if hardware.bf16_supported else "[red]✗[/red]"
    console.print(
        f"    [bold cyan]RAM[/bold cyan]  [green]{ram_str}[/green]"
        f"  [bold cyan]BF16[/bold cyan] {bf16_str}"
        f"  [bold cyan]OS[/bold cyan]  [green]{platform.system()}[/green]"
    )
    console.print()

    if not hardware.gpus:
        console.print(
            "[yellow]⚠ No NVIDIA GPU detected — recommendations will be "
            "model-only (hardware-specific tuning unavailable).[/yellow]"
        )
        console.print()


def print_model_info(model_info: ModelInfo) -> None:
    """Print model parameters and architecture."""
    console.print(f"  [bold cyan]🧠 {model_info.repo_id}[/bold cyan]")
    arch_str = ", ".join(model_info.architectures) or "unknown"
    console.print(
        f"    [bold cyan]Params[/bold cyan] [green]{model_info.params_b:.1f}B[/green]"
        f"  [bold cyan]Type[/bold cyan] [green]{model_info.model_type}[/green]"
    )
    console.print(f"    [bold cyan]Arch[/bold cyan]   [green]{arch_str}[/green]")
    if model_info.hidden_size or model_info.num_layers:
        parts: list[str] = []
        if model_info.hidden_size:
            parts.append(
                f"[bold cyan]Hidden[/bold cyan] [green]{model_info.hidden_size}[/green]"
            )
        if model_info.num_layers:
            parts.append(
                f"[bold cyan]Layers[/bold cyan] [green]{model_info.num_layers}[/green]"
            )
        console.print(f"    {'  '.join(parts)}")
    console.print()


def print_recommendation(rec: Recommendation, model: str) -> None:
    """Print the recommendation table, reasoning, and copy-paste command."""
    rec_table = Table(
        show_header=False,
        title="[bold]⚙  Recommended Parameters[/bold]",
        title_style="bold cyan",
        box=box.ROUNDED,
        border_style="cyan",
        pad_edge=True,
    )
    rec_table.add_column("Parameter", style="bold cyan", width=30)
    rec_table.add_column("Value", style="bold green")
    rec_table.add_row("lora_rank", str(rec.lora_rank))
    rec_table.add_row("lora_alpha", str(rec.lora_alpha))
    rec_table.add_row("max_seq_len", str(rec.max_seq_len))
    rec_table.add_row("batch_size", str(rec.batch_size))
    rec_table.add_row("gradient_accumulation", str(rec.gradient_accumulation_steps))
    rec_table.add_row("learning_rate", f"{rec.learning_rate:.0e}")
    rec_table.add_row("epochs", str(rec.epochs))
    mem = (
        ", ".join(f"{k}: {v}" for k, v in rec.max_memory.items())
        if rec.max_memory
        else "auto"
    )
    rec_table.add_row("max_memory", mem)
    console.print(Panel(rec_table, border_style="green", expand=False))
    console.print()

    console.print("[bold]  💡 Reasoning:[/bold]")
    for reason in rec.reasoning:
        console.print(f"    [dim]•[/dim] {reason}")
    console.print()

    cmd_lines = [
        "aft run \\",
        f"  --model {model} \\",
        "  --dataset <DATASET> \\",
        "  --run-name <RUN_NAME> \\",
        "  --output ./models \\",
    ]
    if rec.max_memory:
        memory_spec = ",".join(f"{k}={v}" for k, v in rec.max_memory.items())
        cmd_lines.append(f'  --max-memory "{memory_spec}" \\')
    cmd_lines.extend(
        [
            f"  --lora-rank {rec.lora_rank} \\",
            f"  --max-seq-len {rec.max_seq_len} \\",
            f"  --epochs {rec.epochs} \\",
            f"  --batch-size {rec.batch_size} \\",
            f"  --grad-accum {rec.gradient_accumulation_steps} \\",
            f"  --learning-rate {rec.learning_rate:.0e}",
        ]
    )
    console.print("[bold]📋 Copy-paste command:[/bold]")
    for line in cmd_lines:
        console.print(f"  [dim]{escape(line)}[/dim]")
    console.print()


def print_pipeline_summary(
    quant_label: str, adapter_dir: Path, merged_dir: Path, gptq_dir: Path
) -> None:
    """Print the output paths of a completed pipeline run."""
    summary = Table(
        show_header=False,
        title="[bold green]✓ Pipeline complete[/bold green]",
        box=box.ROUNDED,
        border_style="green",
        pad_edge=True,
    )
    summary.add_column("Phase", style="bold cyan", width=12)
    summary.add_column("Path", style="white")
    summary.add_row("Adapter", str(adapter_dir))
    summary.add_row("Merged", str(merged_dir))
    summary.add_row(quant_label, str(gptq_dir))
    console.print(Panel(summary, border_style="green", expand=False))
