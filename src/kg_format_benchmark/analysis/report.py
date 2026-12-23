"""`kgfb analyze`: every analysis table of a set of run folders, as CSV files plus one Markdown report."""

import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from kg_format_benchmark.analysis.curves import equal_token_budget, noise_curves
from kg_format_benchmark.analysis.frame import load_predictions
from kg_format_benchmark.analysis.metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, cell_metrics
from kg_format_benchmark.analysis.paired import cochran_table, mcnemar_table
from kg_format_benchmark.analysis.ranks import rank_stability
from kg_format_benchmark.analysis.regression import hit_models
from kg_format_benchmark.analysis.replies import QuestionIndex, load_questions, reply_class_table, with_reply_classes
from kg_format_benchmark.analysis.thinking import thinking_table
from kg_format_benchmark.pipeline.run_dir import RunDirectory, write_atomic

REPORT_FILE = "analysis.md"
MARKDOWN_CELL_METRICS = ("hits_at_1", "hits_at_1_alias")  # the CSV has F1 as well
SECTIONS = {  # table name (CSV file stem) -> (title, what it shows)
    "cells": (
        "Scores per cell",
        f"Mean over seeds, spread across seeds, and a 95% CI from a bootstrap over questions ({BOOTSTRAP_RESAMPLES} "
        f"resamples, seed {BOOTSTRAP_SEED}). Strict and alias Hits@1 here; `cells.csv` also has F1.",
    ),
    "mcnemar": (
        "Exact McNemar against the reference",
        "Per benchmark x setting x model x seed, on strict Hits@1; `p_holm`: Holm over each benchmark and setting.",
    ),
    "cochran": ("Cochran's Q across formats", "Every condition but `no_kg`, on the questions answered in all of them."),
    "regression": (
        "Logistic model of strict Hits@1 (main grid)",
        "`hit ~ condition * model + (1 | question) + (1 | seed)`, the reference as base condition; the seed only "
        "averages over distractors and triple order (D16). `method` says whether the mixed model or the GEE fallback "
        "was fitted.",
    ),
    "rank_stability": (
        "Rank stability (RQ4)",
        "Kendall's tau-b of the model rankings by Hits@1 between two formats (seeds averaged) and between two seeds.",
    ),
    "noise_curves": (
        "Noise curves",
        "Hits@1 per `r` level; `real_ratio` = distractor_triples / evidence_triples, `capped_questions` got the "
        "whole pool, fewer distractors than asked for (D15).",
    ),
    "reply_classes": (
        "Reply classes (D6)",
        "Share of gold / context_entity / outside / empty replies, from the records and the rebuilt subgraphs. "
        "Rows from before subgraph variants are not classified.",
    ),
    "thinking": ("Thinking", "Loop rate and how thinking ended, over the replies with a thinking block."),
    "token_budget": (
        "Hits@1 at equal prompt-token budget",
        "Each format read at the reference's mean prompt length per noise level, by linear interpolation over its "
        "own noise levels (never extrapolated).",
    ),
}


def analysis_tables(frame: pd.DataFrame, questions: QuestionIndex, reference: str) -> dict[str, pd.DataFrame]:
    """Every analysis table of the prediction frame, by name (the keys of `SECTIONS`)."""
    return {
        "cells": cell_metrics(frame),
        "mcnemar": mcnemar_table(frame, reference),
        "cochran": cochran_table(frame),
        "regression": hit_models(frame, reference),
        "rank_stability": rank_stability(frame),
        "noise_curves": noise_curves(frame),
        "reply_classes": reply_class_table(with_reply_classes(frame, questions)),
        "thinking": thinking_table(frame),
        "token_budget": equal_token_budget(frame, reference),
    }


def write_analysis(run_dirs: Sequence[RunDirectory], out: Path, slices_dir: Path, reference: str) -> Path:
    """Write one CSV per analysis table and `analysis.md` into `out`; return the report's path.

    Raises `ValueError` if the run folders hold no successful prediction or differ in triple order.
    """
    frame = load_predictions(run_dirs)
    if frame.empty:
        raise ValueError("the run folders hold no successful prediction")
    tables = analysis_tables(frame, load_questions(slices_dir, frame["benchmark"].unique()), reference)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        write_atomic(out / f"{name}.csv", table.to_csv(index=False))
    report = out / REPORT_FILE
    write_atomic(report, analysis_markdown(run_dirs, frame, tables, reference))
    return report


def analysis_markdown(
    run_dirs: Sequence[RunDirectory], frame: pd.DataFrame, tables: dict[str, pd.DataFrame], reference: str
) -> str:
    """The report: what was analysed, then one section per table."""
    lines = [
        "# Analysis",
        "",
        *(f"- run folder: `{run_dir.path}`" for run_dir in run_dirs),
        f"- predictions: {len(frame)} successful work units, {frame['question_id'].nunique()} questions, "
        f"models: {', '.join(sorted(frame['model'].unique()))}",
        f"- reference format: `{reference}`; seeds: {', '.join(sorted(frame['seed'].unique()))}",
        "- the subgraphs are oracle (they contain the answer path): scores measure how well a model reads a format.",
        "",
    ]
    for name, (title, description) in SECTIONS.items():
        table = tables[name]
        if name == "cells" and not table.empty:
            table = table[table["metric"].isin(MARKDOWN_CELL_METRICS)]
        lines += [f"## {title}", "", description, "", f"File: `{name}.csv`.", ""]
        lines += markdown_table(table) if not table.empty else ["No rows for these runs."]
        lines.append("")
    return "\n".join(lines)


def markdown_table(table: pd.DataFrame) -> list[str]:
    """Lines of a Markdown table of the frame, numbers rounded for reading."""
    return [
        "| " + " | ".join(map(str, table.columns)) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
        *("| " + " | ".join(format_value(value) for value in row) + " |" for row in table.itertuples(index=False)),
    ]


def format_value(value: object) -> str:
    """A table cell: missing as `-`, floats rounded (3 decimals; large ones whole, tiny ones in e-notation)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:.0f}"
        if value != 0 and abs(value) < 0.001:
            return f"{value:.1e}"
        return f"{value:.3f}"
    return str(value).replace("|", "\\|")
