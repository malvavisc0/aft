"""`aft recommend` command."""

import typer
from typing_extensions import Annotated

from aft.cli_ui import (
    banner,
    print_hardware,
    print_model_info,
    print_recommendation,
)
from aft.errors import AftError
from aft.recommend import detect_hardware, fetch_model_info, recommend
from aft.ui import console

#: VRAM assumed when no GPU is present, so the recommendation stays usable.
_HYPOTHETICAL_VRAM_MIB = 24 * 1024


def recommend_cmd(
    model: Annotated[str, typer.Option("--model", help="HF repo ID of the model.")],
    token: Annotated[
        str | None,
        typer.Option("--token", help="HF API token. Falls back to HF_TOKEN."),
    ] = None,
) -> None:
    """Suggest QLoRA fine-tuning parameters for your hardware and model."""
    from huggingface_hub.errors import HfHubHTTPError

    banner()

    with console.status("[bold cyan]Detecting hardware...[/bold cyan]", spinner="dots"):
        hardware = detect_hardware()

    print_hardware(hardware)

    with console.status(
        f"[bold cyan]Fetching model info: {model}...[/bold cyan]",
        spinner="dots",
    ):
        try:
            model_info = fetch_model_info(model, token=token)
        except (AftError, HfHubHTTPError, OSError) as exc:
            console.print(f"[red]Failed to fetch model info: {exc}[/red]")
            raise typer.Exit(1) from exc

    print_model_info(model_info)

    rec_vram_mib = hardware.total_vram_mib
    if not hardware.gpus:
        console.print(
            f"[yellow]⚠ No GPU detected — computing a hypothetical"
            f" recommendation assuming {_HYPOTHETICAL_VRAM_MIB / 1024:.0f}"
            f" GiB VRAM. Do not rely on these settings for actual"
            f" training.[/yellow]"
        )
        console.print()
        rec_vram_mib = _HYPOTHETICAL_VRAM_MIB

    with console.status(
        "[bold cyan]Computing recommendations...[/bold cyan]", spinner="dots"
    ):
        rec = recommend(
            model_info=model_info,
            vram_mib=rec_vram_mib,
            ram_mib=hardware.ram_mib,
            bf16_supported=hardware.bf16_supported,
            gpu_vram_mib=[g.vram_mib for g in hardware.gpus] or None,
        )

    print_recommendation(rec, model)
