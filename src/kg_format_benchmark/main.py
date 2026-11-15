"""Command-line entry point: `kgfb <command> [options]` (alias of `kg-format-benchmark`)."""

import argparse
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.download import download
from kg_format_benchmark.benchmarks.jsonl import write_slice
from kg_format_benchmark.pipeline import RunDirectory, describe_question, load_config, run, start_run, write_summary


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


def run_experiment(config_path: Path | None, resume: Path | None, limit: int | None) -> None:
    """Start a run from a config file, or resume an existing run folder."""
    if resume is not None:
        run(RunDirectory(resume))
        return
    try:
        config = load_config(config_path)
    except ValidationError as error:
        sys.exit(f"invalid config {config_path}:\n{error}")
    suffix = ""
    if limit is not None:
        config = config.with_limit(limit)
        suffix = f"_limit{limit}"
    run_dir = start_run(config, suffix)
    print(f"run folder: {run_dir.path}", flush=True)
    run(run_dir)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(prog="kgfb", description="KG serialization format benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    slices_parser = commands.add_parser("slices", help="download benchmarks and build a fixed question slice from each")
    slices_parser.add_argument("--num-questions", type=int, default=100, help="questions per benchmark")
    slices_parser.add_argument("--seed", type=int, default=0)
    slices_parser.add_argument("--data-dir", type=Path, default=Path("data"), help="holds raw/ and slices/")
    slices_parser.add_argument(
        "--benchmarks", nargs="+", type=BenchmarkName, choices=list(BenchmarkName), default=list(BenchmarkName)
    )

    run_parser = commands.add_parser("run", help="run an experiment config into a new run folder, or resume one")
    run_parser.add_argument("config", type=Path, nargs="?", help="YAML config, e.g. configs/pilot.yaml")
    run_parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue an interrupted run")
    run_parser.add_argument("--limit", type=int, help="at most this many questions per benchmark (trial runs)")

    summarize_parser = commands.add_parser("summarize", help="rebuild summary.csv / summary.md of a run")
    summarize_parser.add_argument("run_dir", type=Path)

    show_parser = commands.add_parser("show", help="print one question's replies across models and conditions")
    show_parser.add_argument("run_dir", type=Path)
    show_parser.add_argument("--question", required=True, help="question id, e.g. hpqa-790")
    show_parser.add_argument("--prompts", action="store_true", help="also print the prompt of every condition")

    args = parser.parse_args(argv)
    if args.command == "slices":
        build_slices(args.benchmarks, args.num_questions, args.seed, args.data_dir)
    elif args.command == "run":
        if (args.config is None) == (args.resume is None):
            run_parser.error("give either a config file or --resume RUN_DIR")
        if args.resume is not None and args.limit is not None:
            run_parser.error("--limit cannot change a run that is being resumed")
        run_experiment(args.config, args.resume, args.limit)
    elif args.command == "summarize":
        table = write_summary(RunDirectory(args.run_dir))
        print(table.to_string(index=False))
    elif args.command == "show":
        print(describe_question(RunDirectory(args.run_dir), args.question, with_prompts=args.prompts))


if __name__ == "__main__":
    main()
