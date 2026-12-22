"""Aggregate a run's predictions into tables: `summary.csv` for analysis, `summary.md` for reading."""

from typing import Any

import pandas as pd

from kg_format_benchmark.llm.budget_forcing import ThinkingStop
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.variants import LEGACY_VARIANT_ID
from kg_format_benchmark.pipeline.config import RunConfig
from kg_format_benchmark.pipeline.merge import union_rows
from kg_format_benchmark.pipeline.run_dir import RunDirectory, write_atomic

GROUP_COLUMNS = ["benchmark", "variant", "model", "condition"]
KEY_COLUMNS = ["benchmark", "question_id", "variant", "model", "condition"]
ALIAS_COLUMN_FALLBACKS = {"hits_at_1_alias": "hits_at_1", "f1_alias": "f1"}  # runs from before answer aliases
THINKING_COLUMNS = ("reasoning_tokens", "thinking_forced")  # runs from before thinking / budget forcing lack them
METRICS = {  # summary column -> (prediction column, aggregation over the successful generations of a group)
    "n": ("question_id", "count"),
    "hits_at_1": ("hits_at_1", "mean"),
    "hits_at_1_alias": ("hits_at_1_alias", "mean"),
    "f1": ("f1", "mean"),
    "f1_alias": ("f1_alias", "mean"),
    "prompt_tokens": ("prompt_tokens", "mean"),
    "completion_tokens": ("completion_tokens", "mean"),
    "reasoning_tokens": ("reasoning_tokens", "mean"),
    "seconds": ("seconds", "mean"),
    "parse_failure_rate": ("parse_failure", "mean"),
    "truncated_rate": ("hit_max_new_tokens", "mean"),
    "thinking_forced_rate": ("thinking_forced", "mean"),
    "loop_rate": ("looped", "mean"),  # of the replies with a thinking block
    **{f"thinking_{stop}": (f"thinking_{stop}", "sum") for stop in ThinkingStop},  # how the thinking ended
}
GRID_METRICS = {"hits_at_1": "Hits@1", "hits_at_1_alias": "Hits@1 with answer aliases"}


def predictions_frame(run_dir: RunDirectory) -> pd.DataFrame:
    """All predictions of a run, one per work unit (`merge.union_rows`), conditions in canonical order.

    Rows from before subgraph variants get the variant `LEGACY_VARIANT_ID`.
    """
    frame = pd.DataFrame(union_rows(run_dir.read_predictions()).rows)
    if frame.empty:
        return frame
    frame["variant"] = frame["variant"].fillna(LEGACY_VARIANT_ID) if "variant" in frame else LEGACY_VARIANT_ID
    frame = frame.drop_duplicates(subset=KEY_COLUMNS, keep="last")
    frame["condition"] = pd.Categorical(frame["condition"], categories=list(Condition), ordered=True)
    return frame


def summarize(run_dir: RunDirectory) -> pd.DataFrame:
    """One row per benchmark x subgraph variant x model x condition: sample size, scores, costs and failure rates.

    Scores and costs are over successful generations only; `errors` counts the failed ones.
    """
    frame = predictions_frame(run_dir)
    if frame.empty:
        return frame
    model_order = [model.key for model in run_dir.read_config().models]
    frame["model"] = pd.Categorical(frame["model"], categories=model_order, ordered=True)
    frame["failed"] = frame["error"].notna()
    frame["parse_failure"] = frame["parsed"].map(len) == 0
    frame = _with_columns_of_older_runs(frame)
    errors = frame.groupby(GROUP_COLUMNS, observed=True)["failed"].sum()
    metrics = frame[~frame["failed"]].groupby(GROUP_COLUMNS, observed=True).agg(**METRICS)
    # every group stays in the table, also when all of its generations failed (n = 0, metrics empty)
    table = metrics.reindex(errors.index)
    table["n"] = table["n"].fillna(0).astype(int)
    table["errors"] = errors.astype(int)
    return table.reset_index()


def write_summary(run_dir: RunDirectory) -> pd.DataFrame:
    """Write `summary.csv` and `summary.md` into the run folder, each at once, and return the summary table."""
    table = summarize(run_dir)
    write_atomic(run_dir.file(RunDirectory.SUMMARY_CSV), table.to_csv(index=False))
    write_atomic(run_dir.file(RunDirectory.SUMMARY_MARKDOWN), summary_markdown(run_dir, table))
    return table


def summary_markdown(run_dir: RunDirectory, table: pd.DataFrame) -> str:
    """A readable report: run facts, Hits@1 grids (models x conditions; strict and with aliases) per benchmark and variant.

    Ends with a table of all metrics.
    """
    config = run_dir.read_config()
    lines = [f"# {run_dir.name}", ""]
    if config.description:
        lines += [config.description, ""]
    lines += [*_run_facts(config, run_dir.read_manifest()), ""]
    if table.empty:
        return "\n".join([*lines, "No predictions yet.", ""])
    for (benchmark, variant), rows in table.groupby(["benchmark", "variant"], sort=False):
        lines += _hits_grids(f"{benchmark}, variant {variant}", rows)
    lines += ["## All metrics", ""]
    lines += _markdown_table(
        list(table.columns),
        [[_format_cell(value) for value in row] for row in table.itertuples(index=False)],
    )
    return "\n".join([*lines, ""])


def _run_facts(config: RunConfig, manifest: dict[str, Any]) -> list[str]:
    """Bullet lines on the run: status and times, git commit, decoding settings and triple order."""
    git = (manifest.get("environment") or {}).get("git") or {}
    generation = config.generation
    guard = generation.loop_guard
    loop_guard = (
        f"cut after the first copy of a loop (min_repeats={guard.min_repeats}, max_period={guard.max_period}, "
        f"min_span={guard.min_span}) or "
        if guard.enabled
        else ""
    )
    return [
        (
            f"- status: {manifest.get('status', 'unknown')}, started {manifest.get('started_at')}, "
            f"finished {manifest.get('finished_at')}"
        ),
        f"- git: {git.get('commit', 'unknown')}{' (uncommitted changes)' if git.get('dirty') else ''}",
        (
            f"- decoding: greedy, max_new_tokens={generation.max_new_tokens} "
            f"(thinking: {loop_guard}at most {generation.thinking_max_new_tokens} tokens, then the answer is forced), "
            f"triple order: {config.triple_order}"
        ),
    ]


def _hits_grids(title_prefix: str, rows: pd.DataFrame) -> list[str]:
    """One models x conditions table per metric in `GRID_METRICS`, for the summary rows of one benchmark and variant."""
    sample_sizes = rows.groupby("model", observed=True)["n"].max().to_dict()
    lines: list[str] = []
    for metric, title in GRID_METRICS.items():
        grid = rows.pivot(index="model", columns="condition", values=metric)
        lines += [f"## {title_prefix}: {title}", ""]
        lines += _markdown_table(
            ["model", "n", *map(str, grid.columns)],
            [[model, sample_sizes[model], *(f"{value:.2f}" for value in values)] for model, values in grid.iterrows()],
        )
        lines.append("")
    return lines


def _with_columns_of_older_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill what older runs (or their rows in a resumed run) lack: alias scores from the strict ones, thinking columns."""
    for column, fallback in ALIAS_COLUMN_FALLBACKS.items():
        frame[column] = frame[column].fillna(frame[fallback]) if column in frame else frame[fallback]
    for column in THINKING_COLUMNS:
        frame[column] = pd.to_numeric(frame.get(column, pd.Series(index=frame.index)), errors="coerce")
    stops = _thinking_stops(frame)
    for stop in ThinkingStop:
        frame[f"thinking_{stop}"] = stops == stop
    frame["looped"] = (stops == ThinkingStop.LOOP).astype(float).where(stops.notna())
    return frame


def _thinking_stops(frame: pd.DataFrame) -> pd.Series:
    """How each reply's thinking ended; rows from before the loop guard get `budget` or `closed` from `thinking_forced`."""
    forced = frame["thinking_forced"]
    without_guard = pd.Series(ThinkingStop.BUDGET, index=frame.index).where(forced == 1, ThinkingStop.CLOSED)
    without_guard = without_guard.where(forced.notna() & frame["reasoning_tokens"].notna())
    return frame["thinking_stop"].fillna(without_guard) if "thinking_stop" in frame else without_guard


def _markdown_table(header: list[str], rows: list[list]) -> list[str]:
    """Lines of a Markdown table."""
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
    ]


def _format_cell(value: object) -> str:
    """Floats with 2 decimals, everything else as is."""
    return f"{value:.2f}" if isinstance(value, float) else str(value)
