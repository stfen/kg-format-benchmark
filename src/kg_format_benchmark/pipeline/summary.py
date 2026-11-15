"""Aggregate a run's predictions into tables: `summary.csv` for analysis, `summary.md` for reading."""

import pandas as pd

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.pipeline.run_dir import RunDirectory

GROUP_COLUMNS = ["benchmark", "model", "condition"]
KEY_COLUMNS = ["benchmark", "question_id", "model", "condition"]


def predictions_frame(run_dir: RunDirectory) -> pd.DataFrame:
    """All predictions of a run, keeping only the latest attempt of each generation, conditions in canonical order."""
    frame = pd.DataFrame(run_dir.read_predictions())
    if frame.empty:
        return frame
    frame = frame.drop_duplicates(subset=KEY_COLUMNS, keep="last")
    frame["condition"] = pd.Categorical(frame["condition"], categories=list(Condition), ordered=True)
    return frame


def summarize(run_dir: RunDirectory) -> pd.DataFrame:
    """One row per benchmark x model x condition: sample size, scores, costs and failure rates.

    Scores and costs are over successful generations only; `errors` counts the failed ones.
    """
    frame = predictions_frame(run_dir)
    if frame.empty:
        return frame
    model_order = [model.name for model in run_dir.read_config().models]
    frame["model"] = pd.Categorical(frame["model"], categories=model_order, ordered=True)
    frame["failed"] = frame["error"].notna()
    frame["parse_failure"] = frame["parsed"].map(len) == 0
    errors = frame.groupby(GROUP_COLUMNS, observed=True)["failed"].sum()
    successful = frame[~frame["failed"]]
    metrics = successful.groupby(GROUP_COLUMNS, observed=True).agg(
        n=("question_id", "count"),
        hits_at_1=("hits_at_1", "mean"),
        f1=("f1", "mean"),
        prompt_tokens=("prompt_tokens", "mean"),
        completion_tokens=("completion_tokens", "mean"),
        seconds=("seconds", "mean"),
        parse_failure_rate=("parse_failure", "mean"),
        truncated_rate=("hit_max_new_tokens", "mean"),
    )
    # every group stays in the table, also when all of its generations failed (n = 0, metrics empty)
    table = metrics.reindex(errors.index)
    table["n"] = table["n"].fillna(0).astype(int)
    table["errors"] = errors.astype(int)
    return table.reset_index()


def write_summary(run_dir: RunDirectory) -> pd.DataFrame:
    """Write `summary.csv` and `summary.md` into the run folder and return the summary table."""
    table = summarize(run_dir)
    table.to_csv(run_dir.file(RunDirectory.SUMMARY_CSV), index=False)
    run_dir.file(RunDirectory.SUMMARY_MARKDOWN).write_text(summary_markdown(run_dir, table), encoding="utf-8")
    return table


def summary_markdown(run_dir: RunDirectory, table: pd.DataFrame) -> str:
    """A readable report: run facts, a Hits@1 grid (models x conditions) per benchmark, and the full table."""
    config = run_dir.read_config()
    manifest = run_dir.read_manifest()
    lines = [f"# {run_dir.name}", ""]
    if config.description:
        lines += [config.description, ""]
    git = (manifest.get("environment") or {}).get("git") or {}
    lines += [
        f"- status: {manifest.get('status', 'unknown')}, started {manifest.get('started_at')}, "
        f"finished {manifest.get('finished_at')}",
        f"- git: {git.get('commit', 'unknown')}{' (uncommitted changes)' if git.get('dirty') else ''}",
        f"- decoding: greedy, max_new_tokens={config.generation.max_new_tokens}",
        "",
    ]
    if table.empty:
        return "\n".join([*lines, "No predictions yet.", ""])
    for benchmark, rows in table.groupby("benchmark", sort=False):
        grid = rows.pivot(index="model", columns="condition", values="hits_at_1")
        sample_sizes = rows.groupby("model", observed=True)["n"].max()
        lines += [f"## {benchmark}: Hits@1", ""]
        lines += _markdown_table(
            ["model", "n", *map(str, grid.columns)],
            [[model, sample_sizes[model], *(f"{value:.2f}" for value in values)] for model, values in grid.iterrows()],
        )
        lines.append("")
    lines += ["## All metrics", ""]
    lines += _markdown_table(
        list(table.columns),
        [[_format_cell(value) for value in row] for row in table.itertuples(index=False)],
    )
    return "\n".join([*lines, ""])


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
