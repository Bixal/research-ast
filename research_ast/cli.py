"""Command-line interface for research-ast.

This CLI uses Typer and Rich. It exposes an `answer` command implementing
the research agent, and a `test ollama` helper to validate connectivity.
"""

from __future__ import annotations

from typing import Optional
from datetime import datetime

import typer
from rich.console import Console
from rich.panel import Panel
from rich.pretty import pretty_repr
from rich.rule import Rule
from rich import box

from .agents.internet import run as run_agent
from .agents.github import GitHubAgent
from .agents.terraform import TerraformAgent
from .agents.databricks import DatabricksAgent
from .agents.aws import AWSAgent
from .core.config import Settings

try:
    import ollama
except Exception as exc:  # pragma: no cover - import error surfaced at runtime
    # Defer raising until command execution so Typer shows help normally.
    ollama = None  # type: ignore[assignment]
    _ollama_import_error = exc
else:
    _ollama_import_error = None


console = Console()

app = typer.Typer(
    help=("research-ast CLI — a local web research agent using Ollama."),
    no_args_is_help=True,
)

test_app = typer.Typer(help="Health checks for integrations", no_args_is_help=True)
app.add_typer(test_app, name="test")


@test_app.command("ollama")
def test_ollama(
    model: str = typer.Option(
        "gpt-oss:20b",
        "--model",
        "-m",
        help="Model name to use (must exist on the Ollama server).",
        rich_help_panel="Ollama",
    ),
    host: Optional[str] = typer.Option(
        None,
        "--host",
        help=(
            "Ollama server host (e.g. http://localhost:11434). "
            "Defaults to OLLAMA_HOST env var or local default."
        ),
        rich_help_panel="Ollama",
    ),
    prompt: str = typer.Option(
        "Describe Earth in one concise paragraph.",
        "--prompt",
        "-p",
        help="Prompt to send while testing connectivity.",
    ),
    no_stream: bool = typer.Option(
        False,
        "--no-stream",
        help="Disable streaming output (print only the final response).",
    ),
) -> None:
    """Send a small prompt to Ollama to verify connectivity.

    Args:
        model (str): Model name to use (must exist on the server).
        host (str | None): Optional Ollama host URL.
        prompt (str): Prompt to send while testing connectivity.
        no_stream (bool): If True, disable streaming and print only the final response.

    Notes:
        Streams model output by default and exits non-zero on failure.
    """
    # Defer import error until command run to keep top-level help working.
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    client = ollama.Client(host=host) if host else ollama.Client()

    console.print(Rule(f"Testing Ollama with model: [bold]{model}[/]"))

    # Quick server touch to surface connectivity issues early.
    try:
        with console.status("Contacting Ollama server...", spinner="dots"):
            _ = client.list()  # fetch available models; validates server reachability
    except Exception as exc:  # pragma: no cover - depends on environment
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    console.print("[green]Connected.[/] Sending test prompt...\n")

    messages = [
        {"role": "user", "content": prompt},
    ]

    try:
        if no_stream:
            with console.status("Waiting for response...", spinner="line"):
                response = client.chat(model=model, messages=messages, stream=False)
            content = response.get("message", {}).get("content", "")
            console.print(Panel.fit(content or "<empty response>", title="Model Output"))
        else:
            console.print(Panel.fit("Streaming response...", title="Model Output"))
            stream = client.chat(model=model, messages=messages, stream=True)
            # Stream tokens as they arrive.
            for chunk in stream:
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    console.print(piece, end="", highlight=False, soft_wrap=True)
            console.print()  # final newline
    except Exception as exc:  # pragma: no cover - runtime dependent
        console.print(
            Panel.fit(
                f"[red]Request failed[/]\n{pretty_repr(exc)}",
                title="Ollama Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=3)

    console.print("\n[bold green]Success:[/] Ollama responded.")


@app.command("answer")
def answer(
    goal: str = typer.Option(
        ..., "--goal", "-g", help="The research question or task."),
    model: str = typer.Option(
        "gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(
        None, "--host", help="Ollama host (e.g., http://localhost:11434)"),
    max_rounds: int = typer.Option(
        None, "--max-rounds", help="Override max rounds."),
    queries_per_round: int = typer.Option(
        None, "--queries-per-round", help="Override queries per round."),
    pages_per_query: int = typer.Option(
        None, "--pages-per-query", help="Override pages per query."),
    min_confidence: float = typer.Option(
        None, "--min-confidence", help="Override min confidence threshold."),
    no_color: bool = typer.Option(
        False, "--no-color", help="Disable colored Rich output."),
) -> None:
    """Run the research agent and print the final answer with sources.

    Args:
        goal (str): The research question or task to answer.
        model (str): Ollama model to use.
        host (str | None): Optional Ollama host URL.
        max_rounds (int | None): Optional override for max rounds.
        queries_per_round (int | None): Optional override for planned queries per round.
        pages_per_query (int | None): Optional override for pages fetched per query.
        min_confidence (float | None): Optional override for decision confidence threshold.
        no_color (bool): Disable colored output if True.
    """

    # Defer import error until command run to keep top-level help working.
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # Validate connectivity first
    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover - environment dependent
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    local_console = Console(no_color=no_color)

    # Build settings with optional CLI overrides
    settings = Settings(
        ollama_model=model,
        ollama_host=host,
        **{
            k: v
            for k, v in dict(
                max_rounds=max_rounds,
                queries_per_round=queries_per_round,
                pages_per_query=pages_per_query,
                min_confidence=min_confidence,
            ).items()
            if v is not None
        },
    )

    def log(msg: str) -> None:
        local_console.print(msg)

    local_console.print(Rule("Research Goal"))
    local_console.print(Panel.fit(goal, title="Goal", border_style="green", box=box.ROUNDED))

    answer_text = run_agent(goal=goal, settings=settings, logger=log)

    local_console.print(Rule("Final Answer"))
    local_console.print(Panel.fit(answer_text, border_style="cyan", box=box.ROUNDED))


@app.command("research")
def research(
    goal: str = typer.Option(
        ..., "--goal", "-g", help="The research question or task."),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Save markdown research document to this path."),
    model: str = typer.Option(
        "gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(
        None, "--host", help="Ollama host (e.g., http://localhost:11434)"),
    max_rounds: int = typer.Option(
        3, "--max-rounds", help="Override max rounds (default: 3)."),
    queries_per_round: int = typer.Option(
        None, "--queries-per-round", help="Override queries per round."),
    pages_per_query: int = typer.Option(
        None, "--pages-per-query", help="Override pages per query."),
    min_confidence: float = typer.Option(
        None, "--min-confidence", help="Override min confidence threshold."),
    no_color: bool = typer.Option(
        False, "--no-color", help="Disable colored Rich output."),
) -> None:
    """Enhanced research agent with iterative planning and markdown output.

    This command provides improved research capabilities with:
    - Iterative query refinement based on findings
    - Enhanced search strategy that builds on previous results
    - Detailed markdown research documents
    - Better source analysis and synthesis

    Example:
        research-ast research -g "What are the latest developments in AI safety?" -o ai_safety_report.md
    """
    from .agents.internet import run_enhanced

    # Defer import error until command run to keep top-level help working.
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    # Validate connectivity first
    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover - environment dependent
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    local_console = Console(no_color=no_color)

    # Generate output filename if not provided
    if not output:
        import re
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_goal = re.sub(r'[^\w\s-]', '', goal)
        safe_goal = re.sub(r'[-\s]+', '-', safe_goal)[:50]
        output = f"research_{safe_goal}_{timestamp}.md"
        local_console.print(f"[dim]Auto-generated output file: {output}[/]")

    # Build settings with optional CLI overrides
    settings = Settings(
        ollama_model=model,
        ollama_host=host,
        max_rounds=max_rounds,  # Default to 3 for enhanced research
        **{
            k: v
            for k, v in dict(
                queries_per_round=queries_per_round,
                pages_per_query=pages_per_query,
                min_confidence=min_confidence,
            ).items()
            if v is not None
        },
    )

    def log(msg: str) -> None:
        local_console.print(msg)

    local_console.print(Rule("Enhanced Research Mode"))
    local_console.print(Panel.fit(goal, title="Research Goal", border_style="green", box=box.ROUNDED))

    local_console.print(f"[dim]Max rounds: {settings.max_rounds}, Output: {output}[/]")

    try:
        answer_text, markdown_doc = run_enhanced(
            goal=goal,
            settings=settings,
            output_file=output,
            logger=log
        )

        local_console.print(Rule("Research Summary"))
        local_console.print(Panel.fit(answer_text, border_style="cyan", box=box.ROUNDED))

        local_console.print(f"\n[bold green]✅ Complete![/] Full research document saved to: [bold]{output}[/]")

        # Show preview of markdown structure
        lines = markdown_doc.split('\n')
        headers = [line for line in lines if line.startswith('#')][:8]
        if headers:
            local_console.print("\n[dim]Document structure:[/]")
            for header in headers:
                level = len(header) - len(header.lstrip('#'))
                indent = "  " * (level - 1)
                local_console.print(f"[dim]{indent}- {header.lstrip('# ')}[/]")

    except Exception as exc:
        local_console.print(
            Panel.fit(
                f"[red]Research failed[/]\n{pretty_repr(exc)}",
                title="Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=3)


@app.command("github-changes")
def github_changes(
    days: int = typer.Option(30, "--days", help="Time window in days (30/60/90)."),
    model: str = typer.Option("gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(None, "--host", help="Ollama host."),
    pages_per_site: int = typer.Option(5, "--pages-per-site", help="How many items per site to collect."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Write CSV to this path."),
    format: str = typer.Option("csv", "--format", help="Output format (csv)."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output."),
) -> None:
    """Collect GitHub updates and output a grouped CSV.

    Args:
        days (int): Time window in days.
        model (str): Ollama model to use.
        host (str | None): Optional Ollama host URL.
        pages_per_site (int): Max items per site to collect.
        output (str | None): Optional file path to write the CSV.
        format (str): Output format; currently only ``"csv"`` is supported.
        no_color (bool): Disable colored output if True.
    """

    # Connectivity check
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    # Settings tuned for GitHub agent
    s = Settings(
        ollama_model=model,
        ollama_host=host,
        pages_per_query=pages_per_site,
        max_rounds=1,
        queries_per_round=3,
    )

    agent = GitHubAgent(settings=s, days=days)

    local_console = Console(no_color=no_color)
    local_console.print(Rule("GitHub Changes"))
    goal = f"Important GitHub updates in the past {days} days"
    local_console.print(Panel.fit(goal, title="Goal", border_style="green", box=box.ROUNDED))

    def log(msg: str) -> None:
        local_console.print(msg)

    # Validate format flag (currently only csv is supported)
    fmt = (format or "csv").strip().lower()
    if fmt != "csv":
        local_console.print(Panel.fit("Only CSV output is supported currently; using csv.", border_style="yellow", box=box.ROUNDED))
        fmt = "csv"

    # Show a simple spinner while processing; detailed per-item logs still print
    with local_console.status("Collecting and processing GitHub changelog items...", spinner="dots"):
        csv_text = agent.run(goal=goal, logger=log)

    if output:
        path = output
    else:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = f"github-changelog-{ts}.csv"

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(csv_text)
        local_console.print(Panel.fit(f"Wrote CSV to {path}", border_style="cyan", box=box.ROUNDED))
    except Exception as exc:  # pragma: no cover
        local_console.print(Panel.fit(f"[red]Failed to write file[/]\n{pretty_repr(exc)}", title="File Error", border_style="red"))

    # Also print a preview panel
    local_console.print(Rule("Preview"))
    local_console.print(Panel.fit(csv_text[:3000] + ("..." if len(csv_text) > 3000 else ""), border_style="cyan", box=box.ROUNDED))


@app.command("terraform-changes")
def terraform_changes(
    days: int = typer.Option(30, "--days", help="Time window in days (default 30)."),
    start_version: str = typer.Option(
        "1.12",
        "--start-version",
        "-s",
        help="Start minor version like '1.12'; iterates 1.13, 1.14, ... until 404.",
    ),
    model: str = typer.Option("gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(None, "--host", help="Ollama host."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Write CSV to this path."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output."),
) -> None:
    """Collect Terraform CLI updates and output a grouped CSV.

    Args:
        days (int): Time window in days.
        start_version (str): Starting minor version series, e.g., ``"1.12"``.
        model (str): Ollama model to use.
        host (str | None): Optional Ollama host URL.
        output (str | None): Optional file path to write the CSV.
        no_color (bool): Disable colored output if True.
    """

    # Connectivity check
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    # Settings tuned for Terraform agent
    s = Settings(
        ollama_model=model,
        ollama_host=host,
        pages_per_query=1,
        max_rounds=1,
        queries_per_round=1,
    )

    agent = TerraformAgent(settings=s, days=days, start_version=start_version)

    local_console = Console(no_color=no_color)
    local_console.print(Rule("Terraform Changes"))
    goal = f"Important Terraform updates in the past {days} days"
    local_console.print(Panel.fit(goal, title="Goal", border_style="green", box=box.ROUNDED))

    def log(msg: str) -> None:
        local_console.print(msg)

    # Show a simple spinner while processing; detailed logs still print
    with local_console.status("Collecting and processing Terraform changelog items...", spinner="dots"):
        csv_text = agent.run(goal=goal, logger=log)

    if output:
        path = output
    else:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = f"terraform-changelog-{ts}.csv"

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(csv_text)
        local_console.print(Panel.fit(f"Wrote CSV to {path}", border_style="cyan", box=box.ROUNDED))
    except Exception as exc:  # pragma: no cover
        local_console.print(Panel.fit(f"[red]Failed to write file[/]\n{pretty_repr(exc)}", title="File Error", border_style="red"))

    # Also print a preview panel
    local_console.print(Rule("Preview"))
    local_console.print(Panel.fit(csv_text[:3000] + ("..." if len(csv_text) > 3000 else ""), border_style="cyan", box=box.ROUNDED))


@app.command("databricks-changes")
def databricks_changes(
    days: int = typer.Option(30, "--days", help="Time window in days (default 30)."),
    model: str = typer.Option("gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(None, "--host", help="Ollama host."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Write CSV to this path."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output."),
) -> None:
    """Collect Databricks release notes and output a grouped CSV.

    Args:
        days (int): Time window in days.
        model (str): Ollama model to use.
        host (str | None): Optional Ollama host URL.
        output (str | None): Optional file path to write the CSV.
        no_color (bool): Disable colored output if True.
    """

    # Connectivity check
    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    # Settings tuned for Databricks agent
    s = Settings(
        ollama_model=model,
        ollama_host=host,
        pages_per_query=200,  # upper bound of items we might keep from the feed
        max_rounds=1,
        queries_per_round=1,
    )

    agent = DatabricksAgent(settings=s, days=days)

    local_console = Console(no_color=no_color)
    local_console.print(Rule("Databricks Changes"))
    goal = f"Important Databricks updates in the past {days} days"
    local_console.print(Panel.fit(goal, title="Goal", border_style="green", box=box.ROUNDED))

    def log(msg: str) -> None:
        local_console.print(msg)

    with local_console.status("Collecting and processing Databricks RSS items...", spinner="dots"):
        csv_text = agent.run(goal=goal, logger=log)

    if output:
        path = output
    else:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = f"databricks-changelog-{ts}.csv"

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(csv_text)
        local_console.print(Panel.fit(f"Wrote CSV to {path}", border_style="cyan", box=box.ROUNDED))
    except Exception as exc:  # pragma: no cover
        local_console.print(Panel.fit(f"[red]Failed to write file[/]\n{pretty_repr(exc)}", title="File Error", border_style="red"))

    # Also print a preview panel
    local_console.print(Rule("Preview"))
    local_console.print(Panel.fit(csv_text[:3000] + ("..." if len(csv_text) > 3000 else ""), border_style="cyan", box=box.ROUNDED))


@app.command("aws-changes")
def aws_changes(
    days: int = typer.Option(30, "--days", help="Time window in days (default 30)."),
    model: str = typer.Option("gpt-oss:20b", "--model", "-m", help="Ollama model name."),
    host: Optional[str] = typer.Option(None, "--host", help="Ollama host."),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Write CSV to this path."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output."),
) -> None:
    """Collect AWS Recent Announcements and output a grouped CSV.

    Args:
        days (int): Time window in days.
        model (str): Ollama model to use.
        host (str | None): Optional Ollama host URL.
        output (str | None): Optional file path to write the CSV.
        no_color (bool): Disable colored output if True.
    """

    if _ollama_import_error is not None or ollama is None:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Missing dependency 'ollama':[/]\n{pretty_repr(_ollama_import_error)}",
                title="Import Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        with console.status("Connecting to Ollama...", spinner="dots"):
            _ = client.list()
    except Exception as exc:  # pragma: no cover
        console.print(
            Panel.fit(
                f"[red]Unable to reach Ollama server[/]\n{pretty_repr(exc)}",
                title="Connection Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    s = Settings(
        ollama_model=model,
        ollama_host=host,
        pages_per_query=200,  # high ceiling for feed items
        max_rounds=1,
        queries_per_round=1,
    )

    agent = AWSAgent(settings=s, days=days)

    local_console = Console(no_color=no_color)
    local_console.print(Rule("AWS Changes"))
    goal = f"Important AWS updates in the past {days} days"
    local_console.print(Panel.fit(goal, title="Goal", border_style="green", box=box.ROUNDED))

    def log(msg: str) -> None:
        local_console.print(msg)

    with local_console.status("Collecting and processing AWS RSS items...", spinner="dots"):
        csv_text = agent.run(goal=goal, logger=log)

    if output:
        path = output
    else:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = f"aws-changelog-{ts}.csv"

    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(csv_text)
        local_console.print(Panel.fit(f"Wrote CSV to {path}", border_style="cyan", box=box.ROUNDED))
    except Exception as exc:  # pragma: no cover
        local_console.print(Panel.fit(f"[red]Failed to write file[/]\n{pretty_repr(exc)}", title="File Error", border_style="red"))

    local_console.print(Rule("Preview"))
    local_console.print(Panel.fit(csv_text[:3000] + ("..." if len(csv_text) > 3000 else ""), border_style="cyan", box=box.ROUNDED))

if __name__ == "__main__":  # pragma: no cover
    app()
