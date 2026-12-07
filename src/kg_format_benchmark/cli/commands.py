"""What each command does, given its parsed arguments."""

import argparse
import sys

from pydantic import ValidationError

from kg_format_benchmark.aliases import build_aliases
from kg_format_benchmark.benchmarks.build import build_slices, build_training_slices
from kg_format_benchmark.pipeline import (
    RunDirectory,
    describe_question,
    load_config,
    run,
    start_run,
    write_summary,
)
from kg_format_benchmark.pipeline.kge_training import load_kge_config, train_kge


def slices_command(args: argparse.Namespace) -> None:
    """`kgfb slices`: download the benchmarks and build their evaluation (or training) slices."""
    build = build_training_slices if args.split == "train" else build_slices
    build(args.benchmarks, args.num_questions, args.seed, args.data_dir)


def aliases_command(args: argparse.Namespace) -> None:
    """`kgfb aliases`: fetch answer aliases from Wikidata into `<aliases-dir>/<benchmark>.json`."""
    build_aliases(args.benchmarks, args.slices_dir, args.aliases_dir)


def train_kge_command(args: argparse.Namespace) -> None:
    """`kgfb train-kge`: train TransE and the KG embedding encoder of every model in the config."""
    try:
        config = load_kge_config(args.config)
    except ValidationError as error:
        sys.exit(f"invalid config {args.config}:\n{error}")
    train_kge(config, retrain=args.retrain)


def run_command(args: argparse.Namespace) -> None:
    """`kgfb run`: start a run from a config file (optionally limited), or resume an existing run folder."""
    if args.resume is not None:
        if args.limit is not None:
            sys.exit("kgfb run: error: --limit cannot change a run that is being resumed")
        run(RunDirectory(args.resume))
        return
    try:
        config = load_config(args.config)
    except ValidationError as error:
        sys.exit(f"invalid config {args.config}:\n{error}")
    suffix = ""
    if args.limit is not None:
        config = config.with_limit(args.limit)
        suffix = f"_limit{args.limit}"
    run_dir = start_run(config, suffix)
    print(f"run folder: {run_dir.path}", flush=True)
    run(run_dir)


def summarize_command(args: argparse.Namespace) -> None:
    """`kgfb summarize`: rebuild a run's summary files and print the table."""
    table = write_summary(RunDirectory(args.run_dir))
    print(table.to_string(index=False))


def show_command(args: argparse.Namespace) -> None:
    """`kgfb show`: print one question's replies across models and conditions."""
    print(describe_question(RunDirectory(args.run_dir), args.question, with_prompts=args.prompts))
