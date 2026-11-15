"""Command-line entry point: `kg-format-benchmark <command> [options]`."""

import argparse
import statistics
from collections.abc import Sequence
from pathlib import Path

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.download import download
from kg_format_benchmark.benchmarks.jsonl import write_slice


def build_slices(names: Sequence[BenchmarkName], num_questions: int, seed: int, data_dir: Path) -> None:
    """Download the raw files of each benchmark, build its slice and write `<data_dir>/slices/<name>.jsonl`."""
    raw_dir = data_dir / "raw"
    for name in names:
        benchmark = BENCHMARKS[name]
        download(benchmark.files, raw_dir)
        questions = benchmark.build_slice(raw_dir, num_questions, seed)
        write_slice(data_dir / "slices" / f"{name}.jsonl", questions)
        sizes = [len(question.subgraph) for question in questions]
        print(
            f"{name}: {len(questions)} questions, triples/question median {statistics.median_low(sizes)} "
            f"(min {min(sizes)}, max {max(sizes)})"
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(prog="kg-format-benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    slices_parser = commands.add_parser("slices", help="download benchmarks and build a fixed question slice from each")
    slices_parser.add_argument("--num-questions", type=int, default=100, help="questions per benchmark")
    slices_parser.add_argument("--seed", type=int, default=0)
    slices_parser.add_argument("--data-dir", type=Path, default=Path("data"), help="holds raw/ and slices/")
    slices_parser.add_argument(
        "--benchmarks", nargs="+", type=BenchmarkName, choices=list(BenchmarkName), default=list(BenchmarkName)
    )

    args = parser.parse_args(argv)
    if args.command == "slices":
        build_slices(args.benchmarks, args.num_questions, args.seed, args.data_dir)


if __name__ == "__main__":
    main()
