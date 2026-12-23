"""The prediction rows of one or more run folders as one table, with the columns every analysis groups by."""

from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd

from kg_format_benchmark.llm.budget_forcing import ThinkingStop
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.variants import FILL_TO_40, LEGACY_VARIANT_ID, RATIO_PREFIX, Ablation
from kg_format_benchmark.pipeline.merge import union_rows
from kg_format_benchmark.pipeline.run_dir import RunDirectory

SETTING_COLUMNS = ["benchmark", "noise", "ablation"]  # one experiment setting: the variant without its seed
CELL_COLUMNS = [*SETTING_COLUMNS, "model", "condition"]  # one cell of a results table, averaged over seeds
SCORE_COLUMNS = ("hits_at_1", "hits_at_1_alias", "f1", "f1_alias")
ALIAS_FALLBACKS = {"hits_at_1_alias": "hits_at_1", "f1_alias": "f1"}  # runs from before answer aliases
NUMERIC_COLUMNS = (
    "prompt_tokens",
    "evidence_triples",
    "distractor_triples",
    "subgraph_seed",
    "reasoning_tokens",
    "reasoning_tokens_generated",
    "thinking_forced",
)


class MixedTripleOrderError(ValueError):
    """Run folders whose prompts show the triples in different orders, so their predictions cannot be pooled."""


def load_predictions(run_dirs: Sequence[RunDirectory]) -> pd.DataFrame:
    """The successful predictions of every run folder, one per work-unit key (see `prediction_frame`).

    The key does not contain the triple order, so rows of the same unit in two orders would silently replace each
    other: raises `MixedTripleOrderError`, listing each folder's order, unless every row has the same one.
    """
    rows_by_run = [(run_dir, run_dir.read_predictions()) for run_dir in run_dirs]
    orders_by_run = [(run_dir, sorted({_triple_order(row) for row in rows})) for run_dir, rows in rows_by_run]
    if len({order for _, orders in orders_by_run for order in orders}) > 1:
        listing = "; ".join(f"{run_dir.path}: {', '.join(orders)}" for run_dir, orders in orders_by_run if orders)
        raise MixedTripleOrderError(f"runs with different triple_order cannot be analysed together ({listing})")
    return prediction_frame(row for _, rows in rows_by_run for row in rows)


def prediction_frame(rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """One row per work unit that finished without an error (`merge.union_rows`), with the analysis columns filled.

    Rows from before subgraph variants get the variant `LEGACY_VARIANT_ID`, noise `fill_to_40` and no ablation;
    `seed` is the subgraph seed as text, or the variant id for those rows. Alias scores of runs from before answer
    aliases are the strict ones. `thinking_stop` of rows from before the loop guard comes from `thinking_forced`.
    """
    frame = pd.DataFrame(union_rows(rows).rows)
    if frame.empty:
        return frame
    frame = frame[frame["error"].isna()].reset_index(drop=True)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") if column in frame else float("nan")
    frame["variant"] = _filled(frame, "variant", LEGACY_VARIANT_ID)
    frame["noise"] = _filled(frame, "noise", FILL_TO_40)
    frame["ablation"] = _filled(frame, "ablation", Ablation.NONE.value)
    seeds = frame["subgraph_seed"].map(lambda seed: "" if pd.isna(seed) else str(int(seed)))
    frame["seed"] = seeds.where(seeds != "", frame["variant"])
    for column, fallback in ALIAS_FALLBACKS.items():
        frame[column] = frame[column].fillna(frame[fallback]) if column in frame else frame[fallback]
    for column in SCORE_COLUMNS:
        frame[column] = frame[column].astype(float)
    frame["thinking_stop"] = _thinking_stops(frame)
    return frame


def mean_over_seeds(rows: pd.DataFrame, column: str) -> float:
    """The mean over seeds of the per-seed means of a column (each seed weighs the same)."""
    return float(rows.groupby("seed")[column].mean().mean())


def condition_rank(condition: str) -> int:
    """Sort key of a condition: the canonical order of `Condition`, unknown conditions after it."""
    order = list(Condition)
    return order.index(Condition(condition)) if condition in order else len(order)


def noise_rank(noise: str) -> float:
    """Sort key of a noise level: `fill_to_40` first, then the ratios in increasing order."""
    return -1.0 if noise == FILL_TO_40 else float(noise.removeprefix(RATIO_PREFIX))


def ordered(table: pd.DataFrame) -> pd.DataFrame:
    """The table sorted by benchmark, noise, ablation, model, seed and condition (those it has), canonically."""
    if table.empty:
        return table.reset_index(drop=True)
    keys = {
        "benchmark": None,
        "noise": noise_rank,
        "ablation": None,
        "model": None,
        "seed": None,
        "condition": condition_rank,
    }
    present = [column for column in keys if column in table]
    sort_frame = pd.DataFrame(
        {column: table[column].map(rank) if (rank := keys[column]) else table[column] for column in present}
    )
    order = sort_frame.sort_values(present, kind="stable").index
    return table.loc[order].reset_index(drop=True)


def _triple_order(row: dict[str, Any]) -> str:
    """The triple order of a prediction row; rows from before the setting existed show the order as built."""
    return row.get("triple_order") or TripleOrder.AS_BUILT.value


def _filled(frame: pd.DataFrame, column: str, default: str) -> pd.Series:
    """A text column with its missing values (or the whole column, if absent) set to `default`."""
    return frame[column].fillna(default) if column in frame else pd.Series(default, index=frame.index)


def _thinking_stops(frame: pd.DataFrame) -> pd.Series:
    """How each reply's thinking ended; rows from before the loop guard get `budget` or `closed` from `thinking_forced`."""
    forced = frame["thinking_forced"]
    without_guard = pd.Series(ThinkingStop.BUDGET.value, index=frame.index).where(forced == 1, ThinkingStop.CLOSED.value)
    without_guard = without_guard.where(forced.notna() & frame["reasoning_tokens"].notna())
    return frame["thinking_stop"].fillna(without_guard) if "thinking_stop" in frame else without_guard
