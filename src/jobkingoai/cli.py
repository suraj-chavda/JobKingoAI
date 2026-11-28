"""Typer CLI entry point for JobKingoAI (cross-platform macOS, Linux, Windows CMD)."""

from __future__ import annotations

import typer
from rich.console import Console

from jobkingoai import __app_name__, __version__
from jobkingoai.cli_repl import JobKingoAIShell
from jobkingoai.config import get_app_dir
from jobkingoai.web import run_web_server

app = typer.Typer(
    name="jobkingoai",
    help="JobKingoAI - Text-first AI job search, ATS-standard resume generator, and auto-apply CLI.",
    invoke_without_command=True,
    no_args_is_help=False,
)
console = Console()


@app.callback()
def launch_shell(ctx: typer.Context) -> None:
    """Launch the interactive JobKingoAI CLI (default when no subcommand is given)."""
    if ctx.invoked_subcommand is None:
        JobKingoAIShell().run()


@app.command()
def search(
    query: str = typer.Argument("python", help="Job role or skill keyword to search."),
) -> None:
    """Fetch latest live jobs and rank them by your Profile Match Score."""
    JobKingoAIShell().cmd_search(query)


@app.command()
def keys() -> None:
    """Configure and test your LLM API key (OpenAI, Gemini, Anthropic, Groq, Ollama)."""
    JobKingoAIShell().cmd_keys()


@app.command()
def smtp() -> None:
    """Configure and test SMTP Auto-Mail settings."""
    JobKingoAIShell().cmd_smtp()


@app.command()
def profile() -> None:
    """Set up your candidate profile or import an existing resume."""
    JobKingoAIShell().cmd_profile()


@app.command()
def tracker() -> None:
    """Show your job application tracker."""
    JobKingoAIShell().cmd_tracker()


@app.command()
def analytics() -> None:
    """Show job search & application pipeline analytics."""
    JobKingoAIShell().cmd_analytics()


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", help="Host to bind (use 0.0.0.0 for mobile/LAN access)."),
    port: int = typer.Option(8765, help="Port for the web dashboard."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser."),
) -> None:
    """Launch the responsive JobKingoAI Web Dashboard (desktop & mobile)."""
    console.print(f"[bold cyan]Starting JobKingoAI Web Dashboard[/] at http://{host}:{port}")
    console.print("[dim]Press Ctrl+C to stop.[/]")
    run_web_server(host=host, port=port, open_browser=not no_browser)


@app.command()
def version() -> None:
    """Show JobKingoAI version and data directory."""
    console.print(f"[bold cyan]{__app_name__}[/] v{__version__}")
    console.print(f"Data directory: {get_app_dir()}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
