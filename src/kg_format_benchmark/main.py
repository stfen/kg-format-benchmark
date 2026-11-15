"""Command-line entry point: `kgfb <command> [options]` (alias of `kg-format-benchmark`)."""

from collections.abc import Sequence

from kg_format_benchmark.cli import build_parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and run the chosen command."""
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
