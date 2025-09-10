"""Module entry point for `python -m research_ast`."""

from .cli import app


def main() -> None:
    """Run the Typer app."""
    app()


if __name__ == "__main__":  # pragma: no cover
    main()

