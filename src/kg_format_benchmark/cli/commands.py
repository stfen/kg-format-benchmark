"""What each command does, given its parsed arguments."""

import argparse
import sys

from pydantic import ValidationError

from kg_format_benchmark.aliases import build_aliases
from kg_format_benchmark.benchmarks.build import build_slices
from kg_format_benchmark.llm.loops import LoopGuard
from kg_format_benchmark.pipeline import (
    RunDirectory,
    describe_question,
    load_config,
    run,
    start_run,
    write_summary,
)
from kg_format_benchmark.pipeline.loop_replay import loop_table, model_token_ids, replay_rows


def slices_command(args: argparse.Namespace) -> None:
    """`kgfb slices`: download the benchmarks and build their question slices."""
    build_slices(args.benchmarks, args.num_questions, args.question_seed, args.data_dir, args.keep_question_ids)


def aliases_command(args: argparse.Namespace) -> None:
    """`kgfb aliases`: fetch answer aliases from Wikidata into `<aliases-dir>/<benchmark>.json`."""
    build_aliases(args.benchmarks, args.slices_dir, args.aliases_dir)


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


def loops_command(args: argparse.Namespace) -> None:
    """`kgfb loops`: replay the loop guard on a run's stored reasoning; print loops found and tokens saved."""
    guard = LoopGuard(args.min_repeats, args.max_period, args.min_span)
    table = loop_table(replay_rows(RunDirectory(args.run_dir).read_predictions(), model_token_ids, guard))
    print(f"loop guard: {guard}")
    print("no stored reasoning" if table.empty else table.to_string(index=False, float_format="{:.2f}".format))
