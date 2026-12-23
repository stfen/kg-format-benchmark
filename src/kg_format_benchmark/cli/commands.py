"""What each command does, given its parsed arguments."""

import argparse
import sys

from pydantic import ValidationError

from kg_format_benchmark.aliases import build_aliases
from kg_format_benchmark.analysis.noise import (
    BEGIN_MARKER,
    END_MARKER,
    has_generated_block,
    reference_token_counter,
    replace_generated_block,
    run_audit,
)
from kg_format_benchmark.analysis.report import write_analysis
from kg_format_benchmark.benchmarks.build import build_slices
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm.loops import LoopGuard
from kg_format_benchmark.models.formats import MissingTemplateError
from kg_format_benchmark.models.formats.verbalization import read_templates, verbalization_path
from kg_format_benchmark.models.formats.verbalization_check import CheckReport, check_templates, question_triples
from kg_format_benchmark.pipeline import (
    RunConfig,
    RunDirectory,
    describe_question,
    load_config,
    run,
    start_run,
    write_summary,
)
from kg_format_benchmark.pipeline.loop_replay import loop_table, model_token_ids, replay_rows
from kg_format_benchmark.pipeline.merge import MergeError, conflict_lines, merge_runs, union_rows
from kg_format_benchmark.pipeline.run_dir import ConfigMismatchError
from kg_format_benchmark.pipeline.runner import open_run
from kg_format_benchmark.pipeline.schedule import SessionOptions, deadline_from, local_now, select_models
from kg_format_benchmark.pipeline.status import status_report


def slices_command(args: argparse.Namespace) -> None:
    """`kgfb slices`: download the benchmarks and build their question slices."""
    build_slices(args.benchmarks, args.num_questions, args.question_seed, args.data_dir, args.keep_question_ids)


def aliases_command(args: argparse.Namespace) -> None:
    """`kgfb aliases`: fetch answer aliases from Wikidata into `<aliases-dir>/<benchmark>.json`."""
    build_aliases(args.benchmarks, args.slices_dir, args.aliases_dir)


def verbalization_check_command(args: argparse.Namespace) -> None:
    """`kgfb verbalization check`: check each benchmark's templates against its evidence and distractor pools.

    Prints every problem and, as info, the templates no triple uses; exits with 1 if there is any problem.
    """
    problem_count = 0
    for name in args.benchmarks:
        path = verbalization_path(args.verbalization_dir, name)
        if not path.exists():
            sys.exit(f"kgfb verbalization check: error: {path} not found")
        report = check_templates(read_templates(path), question_triples(read_slice(args.slices_dir / f"{name}.jsonl")))
        print("\n".join(_check_lines(name, report)))
        problem_count += len(report.problems)
    print(f"total: {problem_count} problems")
    if problem_count:
        sys.exit(1)


def _check_lines(name: str, report: CheckReport) -> list[str]:
    """A benchmark's check result: a count line, then one line per problem and per unused template."""
    return [
        f"{name}: {report.relations} relations, {report.triples} triples rendered, {len(report.problems)} problems,"
        f" {len(report.unused)} unused templates",
        *(f"  problem: {problem}" for problem in report.problems),
        *(f"  info: unused template {relation!r}" for relation in report.unused),
    ]


def run_command(args: argparse.Namespace) -> None:
    """`kgfb run`: start or resume a run folder for one session; a pause at the deadline or on a signal exits with 0."""
    run_dir = _run_folder(args)
    print(f"run folder: {run_dir.path}", flush=True)
    options = SessionOptions(
        models=tuple(args.models) if args.models else None,
        shard=args.shard,
        deadline=deadline_from(args.until, args.max_hours, local_now()),
    )
    print(f"session {run(run_dir, options=options)}", flush=True)


def _run_folder(args: argparse.Namespace) -> RunDirectory:
    """The run folder `kgfb run` works on: the resumed one, the one at `--run-dir`, or a new one named after the config."""
    if args.resume is not None:
        if args.limit is not None:
            sys.exit("kgfb run: error: --limit cannot change a run that is being resumed")
        if args.run_dir is not None:
            sys.exit("kgfb run: error: give --run-dir with a CONFIG, not with --resume")
        run_dir = RunDirectory(args.resume)
        _check_models(run_dir.read_config(), args.models)
        return run_dir
    config = _load_config(args)
    _check_models(config, args.models)
    try:
        if args.run_dir is None:
            return start_run(config, f"_limit{args.limit}" if args.limit is not None else "")
        return open_run(config, args.run_dir)
    except (ConfigMismatchError, MissingTemplateError) as error:
        sys.exit(f"kgfb run: error: {error}")


def _check_models(config: RunConfig, models: list[str] | None) -> None:
    """Exit with the config's model names if `--models` names one it does not have."""
    try:
        select_models(config, models)
    except ValueError as error:
        sys.exit(f"kgfb run: error: {error}")


def _load_config(args: argparse.Namespace) -> RunConfig:
    """The config file of `kgfb run`, limited by `--limit`; exits with every problem listed if it is invalid."""
    try:
        config = load_config(args.config)
    except ValidationError as error:
        sys.exit(f"invalid config {args.config}:\n{error}")
    return config.with_limit(args.limit) if args.limit is not None else config


def status_command(args: argparse.Namespace) -> None:
    """`kgfb status`: units done per model and benchmark, ETA, locks, sessions and conflicting duplicates."""
    print(status_report(RunDirectory(args.run_dir)))


def summarize_command(args: argparse.Namespace) -> None:
    """`kgfb summarize`: rebuild a run's summary files and print the table (and duplicates whose replies differ)."""
    run_dir = RunDirectory(args.run_dir)
    table = write_summary(run_dir)
    print(table.to_string(index=False))
    _print_conflicts(run_dir)


def show_command(args: argparse.Namespace) -> None:
    """`kgfb show`: print one question's replies across models and conditions."""
    run_dir = RunDirectory(args.run_dir)
    print(describe_question(run_dir, args.question, with_prompts=args.prompts))
    _print_conflicts(run_dir)


def merge_command(args: argparse.Namespace) -> None:
    """`kgfb merge`: copy the sessions of run folders made elsewhere into one; print the units and the conflicts."""
    try:
        union = merge_runs(args.out, args.run_dirs)
    except MergeError as error:
        sys.exit(f"kgfb merge: error: {error}")
    print(f"{args.out}: {len(union.rows)} units from {len(args.run_dirs)} run folders")
    print("\n".join(conflict_lines(union)) or "no duplicates")


def loops_command(args: argparse.Namespace) -> None:
    """`kgfb loops`: replay the loop guard on a run's stored reasoning; print loops found and tokens saved."""
    guard = LoopGuard(args.min_repeats, args.max_period, args.min_span)
    table = loop_table(replay_rows(RunDirectory(args.run_dir).read_predictions(), model_token_ids, guard))
    print(f"loop guard: {guard}")
    print("no stored reasoning" if table.empty else table.to_string(index=False, float_format="{:.2f}".format))


def noise_audit_command(args: argparse.Namespace) -> None:
    """`kgfb noise-audit`: measure the distractor noise of the slices and rewrite the generated tables of the audit document."""
    document = args.doc.read_text(encoding="utf-8")
    if not has_generated_block(document):
        sys.exit(f"kgfb noise-audit: error: {args.doc} has no {BEGIN_MARKER} … {END_MARKER} block")
    tables = run_audit(args.data_dir, reference_token_counter(args.tokenizer), args.tokenizer)
    args.doc.write_text(replace_generated_block(document, tables), encoding="utf-8")
    print(tables)


def analyze_command(args: argparse.Namespace) -> None:
    """`kgfb analyze`: write the analysis tables of the run folders as CSV files and `analysis.md` into `--out`."""
    missing = [str(path) for path in args.run_dirs if not path.is_dir()]
    if missing:
        sys.exit(f"kgfb analyze: error: not a run folder: {', '.join(missing)}")
    run_dirs = [RunDirectory(path) for path in args.run_dirs]
    try:
        report = write_analysis(run_dirs, args.out, args.slices_dir, args.reference)
    except ValueError as error:
        sys.exit(f"kgfb analyze: error: {error}")
    _print_conflicts(*run_dirs)
    print(f"analysis written to {report}")


def _print_conflicts(*run_dirs: RunDirectory) -> None:
    """Print to stderr the duplicate generations of the runs, if any (e.g. the same unit on two stations)."""
    lines = conflict_lines(union_rows(row for run_dir in run_dirs for row in run_dir.read_predictions()))
    if lines:
        print("\n".join(lines), file=sys.stderr)
