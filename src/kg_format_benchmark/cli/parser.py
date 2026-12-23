"""The command-line interface: one subcommand per task, each bound to its handler in `commands.py`."""

import argparse
from datetime import time
from pathlib import Path

from kg_format_benchmark.analysis.noise import REFERENCE_TOKENIZER
from kg_format_benchmark.analysis.paired import DEFAULT_REFERENCE
from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS, BenchmarkName
from kg_format_benchmark.cli.commands import (
    aliases_command,
    analyze_command,
    loops_command,
    merge_command,
    noise_audit_command,
    run_command,
    show_command,
    slices_command,
    status_command,
    summarize_command,
    verbalization_check_command,
)
from kg_format_benchmark.llm.loops import MAX_PERIOD, MIN_REPEATS, MIN_SPAN
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.pipeline.schedule import Shard


def build_parser() -> argparse.ArgumentParser:
    """The `kgfb` parser; the parsed arguments carry the chosen command's handler as `args.handler`."""
    parser = argparse.ArgumentParser(prog="kgfb", description="KG serialization format benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_slices(commands)
    _add_aliases(commands)
    _add_verbalization(commands)
    _add_run(commands)
    _add_status(commands)
    _add_summarize(commands)
    _add_show(commands)
    _add_merge(commands)
    _add_loops(commands)
    _add_noise_audit(commands)
    _add_analyze(commands)
    return parser


def _add_slices(commands: argparse._SubParsersAction) -> None:
    """`kgfb slices [--num-questions N] [--question-seed S] [--keep-question-ids] [--data-dir DIR] [--benchmarks ...]`."""
    slices = commands.add_parser("slices", help="download benchmarks and build a fixed question slice from each")
    slices.add_argument("--num-questions", type=int, default=100, help="questions per benchmark")
    slices.add_argument("--question-seed", type=int, default=0, help="picks the questions and their fallback distractors")
    slices.add_argument(
        "--keep-question-ids", action="store_true", help="rebuild the questions of the existing slice files instead of sampling"
    )
    slices.add_argument("--data-dir", type=Path, default=Path("data"), help="holds raw/ and slices/")
    _add_benchmarks_option(slices)
    slices.set_defaults(handler=slices_command)


def _add_aliases(commands: argparse._SubParsersAction) -> None:
    """`kgfb aliases [--slices-dir DIR] [--aliases-dir DIR] [--benchmarks ...]`."""
    aliases = commands.add_parser("aliases", help="fetch other names of the gold answers from Wikidata")
    aliases.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    aliases.add_argument("--aliases-dir", type=Path, default=Path("data/aliases"))
    _add_benchmarks_option(aliases)
    aliases.set_defaults(handler=aliases_command)


def _add_verbalization(commands: argparse._SubParsersAction) -> None:
    """`kgfb verbalization check [--slices-dir DIR] [--verbalization-dir DIR] [--benchmarks ...]`."""
    verbalization = commands.add_parser("verbalization", help="the relation templates of the natural_language condition")
    actions = verbalization.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check", help="check the templates against every evidence and distractor-pool triple")
    check.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    check.add_argument("--verbalization-dir", type=Path, default=Path("data/verbalization"))
    _add_benchmarks_option(check)
    check.set_defaults(handler=verbalization_check_command)


def _add_benchmarks_option(command: argparse.ArgumentParser) -> None:
    """`--benchmarks ...`, defaulting to the open-answer benchmarks."""
    command.add_argument(
        "--benchmarks", nargs="+", type=BenchmarkName, choices=list(BenchmarkName), default=list(DEFAULT_BENCHMARKS)
    )


def _add_run(commands: argparse._SubParsersAction) -> None:
    """`kgfb run (CONFIG [--run-dir PATH] [--limit N] | --resume RUN_DIR)` plus the session options.

    Session options: `[--models KEY ...] [--shard K/N] [--until HH:MM] [--max-hours H]`.
    """
    run = commands.add_parser("run", help="run an experiment config into a run folder, or resume one")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("config", type=Path, nargs="?", help="YAML config, e.g. configs/pilot.yaml")
    source.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue an interrupted run")
    run.add_argument(
        "--run-dir", type=Path, metavar="PATH", help="start the run in PATH, or resume it if PATH holds the same config"
    )
    run.add_argument("--limit", type=int, help="at most this many questions per benchmark (trial runs)")
    run.add_argument("--models", nargs="+", metavar="KEY", help="only these models, by key or alias (e.g. qwen2b-think)")
    run.add_argument("--shard", type=_shard, metavar="K/N", help="only part K of N of the questions (stable hash)")
    run.add_argument("--until", type=_clock_time, metavar="HH:MM", help="stop before this local time (its next occurrence)")
    run.add_argument("--max-hours", type=float, metavar="H", help="stop before H hours have passed")
    run.set_defaults(handler=run_command)


def _shard(text: str) -> Shard:
    """`--shard K/N` as a `Shard`."""
    try:
        return Shard.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _clock_time(text: str) -> str:
    """`--until HH:MM`, checked."""
    try:
        time.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a time like 07:30") from error
    return text


def _add_status(commands: argparse._SubParsersAction) -> None:
    """`kgfb status RUN_DIR`."""
    status = commands.add_parser("status", help="units done per model and benchmark, ETA, locks and sessions of a run")
    status.add_argument("run_dir", type=Path)
    status.set_defaults(handler=status_command)


def _add_merge(commands: argparse._SubParsersAction) -> None:
    """`kgfb merge OUT RUN_DIR [RUN_DIR ...]`."""
    merge = commands.add_parser("merge", help="merge copies of one run made elsewhere into one run folder")
    merge.add_argument("out", type=Path, help="the merged run folder (created, or added to)")
    merge.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    merge.set_defaults(handler=merge_command)


def _add_summarize(commands: argparse._SubParsersAction) -> None:
    """`kgfb summarize RUN_DIR`."""
    summarize = commands.add_parser("summarize", help="rebuild summary.csv / summary.md of a run")
    summarize.add_argument("run_dir", type=Path)
    summarize.set_defaults(handler=summarize_command)


def _add_show(commands: argparse._SubParsersAction) -> None:
    """`kgfb show RUN_DIR --question ID [--prompts]`."""
    show = commands.add_parser("show", help="print one question's replies across models and conditions")
    show.add_argument("run_dir", type=Path)
    show.add_argument("--question", required=True, help="question id, e.g. hpqa-795")
    show.add_argument("--prompts", action="store_true", help="also print the prompt of every condition")
    show.set_defaults(handler=show_command)


def _add_loops(commands: argparse._SubParsersAction) -> None:
    """`kgfb loops RUN_DIR [--min-repeats N] [--max-period N] [--min-span N]`."""
    loops = commands.add_parser("loops", help="replay the loop guard on a run's stored reasoning (to tune it)")
    loops.add_argument("run_dir", type=Path)
    loops.add_argument("--min-repeats", type=int, default=MIN_REPEATS, help="back-to-back copies that make a loop")
    loops.add_argument("--max-period", type=int, default=MAX_PERIOD, help="longest repeated block, in tokens")
    loops.add_argument("--min-span", type=int, default=MIN_SPAN, help="fewest tokens the copies must cover")
    loops.set_defaults(handler=loops_command)


def _add_noise_audit(commands: argparse._SubParsersAction) -> None:
    """`kgfb noise-audit [--data-dir DIR] [--doc PATH] [--tokenizer MODEL]`."""
    audit = commands.add_parser("noise-audit", help="measure the distractor noise of the slices; rewrite the audit tables")
    audit.add_argument("--data-dir", type=Path, default=Path("data"), help="holds raw/ and slices/")
    audit.add_argument(
        "--doc", type=Path, default=Path("docs/noise-audit.md"), help="document whose generated block is rewritten"
    )
    audit.add_argument("--tokenizer", default=REFERENCE_TOKENIZER, help="model whose tokenizer counts the prompt tokens")
    audit.set_defaults(handler=noise_audit_command)


def _add_analyze(commands: argparse._SubParsersAction) -> None:
    """`kgfb analyze RUN_DIR [RUN_DIR ...] --out DIR [--reference FORMAT] [--slices-dir DIR]`."""
    analyze = commands.add_parser("analyze", help="statistics of one or more run folders as CSV files and a Markdown report")
    analyze.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    analyze.add_argument("--out", type=Path, required=True, metavar="DIR", help="folder for the CSV files and analysis.md")
    analyze.add_argument(
        "--reference",
        default=DEFAULT_REFERENCE,
        choices=[condition.value for condition in Condition if condition != Condition.NO_KG],
        help="the format every other condition is compared with",
    )
    analyze.add_argument("--slices-dir", type=Path, default=Path("data/slices"), help="rebuilds the subgraphs of the replies")
    analyze.set_defaults(handler=analyze_command)
