"""CLI application wiring (entry point: `aft`)."""

import typer

from aft.cli_quantize import push_cmd, quantize_cmd
from aft.cli_recommend import recommend_cmd
from aft.cli_run import run_cmd

app = typer.Typer(
    name="aft",
    help=(
        "[bold cyan]Fine-tune and quantize models"
        " for instruction following.[/bold cyan]"
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)

app.command("recommend")(recommend_cmd)
app.command("run")(run_cmd)
app.command("quantize")(quantize_cmd)
app.command("push")(push_cmd)
