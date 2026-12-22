"""Paired tests between conditions on the same questions: exact McNemar against a reference format, Cochran's Q
across all formats, both with Holm's correction.

Tests are per benchmark x setting x model x seed, on strict Hits@1: within one seed the conditions show the same
triples, so the pairs differ only in the serialization.
"""

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from kg_format_benchmark.analysis.frame import SETTING_COLUMNS, ordered
from kg_format_benchmark.models.conditions import Condition

DEFAULT_REFERENCE = Condition.EDGE_LIST.value
TEST_COLUMNS = [*SETTING_COLUMNS, "model", "seed"]  # one set of paired tests
FAMILY_COLUMNS = SETTING_COLUMNS  # Holm's correction runs over all tests of a benchmark and setting


def mcnemar_exact(reference_only: int, condition_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs (a binomial test of the two counts at p = 0.5).

    `reference_only`: questions only the reference got right; `condition_only`: only the other condition.
    """
    discordant = reference_only + condition_only
    if discordant == 0:
        return 1.0
    smaller = min(reference_only, condition_only)
    tail = sum(math.comb(discordant, count) for count in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def cochran_q(hits: np.ndarray) -> tuple[float, float]:
    """Cochran's Q and its chi-square p-value for 0/1 outcomes, one row per question, one column per condition.

    A table where every question has the same outcome under every condition has Q = 0 and p = 1.
    """
    conditions = hits.shape[1]
    column_totals = hits.sum(axis=0)
    row_totals = hits.sum(axis=1)
    total = hits.sum()
    denominator = conditions * total - (row_totals**2).sum()
    if denominator == 0:
        return 0.0, 1.0
    statistic = (conditions - 1) * (conditions * (column_totals**2).sum() - total**2) / denominator
    return float(statistic), float(chi2.sf(statistic, conditions - 1))


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values (step-down, monotone, capped at 1), in the order given."""
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def mcnemar_table(frame: pd.DataFrame, reference: str = DEFAULT_REFERENCE) -> pd.DataFrame:
    """Every condition against `reference` on the questions both answered, per benchmark x setting x model x seed."""
    rows = []
    for group, rows_of_group in frame.groupby(TEST_COLUMNS, sort=False):
        hits = _hit_matrix(rows_of_group)
        if reference not in hits:
            continue
        for condition in hits.columns:
            if condition == reference:
                continue
            paired = hits[[reference, condition]].dropna()
            reference_only = int(((paired[reference] == 1) & (paired[condition] == 0)).sum())
            condition_only = int(((paired[reference] == 0) & (paired[condition] == 1)).sum())
            rows.append(
                {
                    **dict(zip(TEST_COLUMNS, group, strict=True)),
                    "condition": condition,
                    "reference": reference,
                    "questions": len(paired),
                    "reference_hits_at_1": paired[reference].mean(),
                    "hits_at_1": paired[condition].mean(),
                    "reference_only": reference_only,
                    "condition_only": condition_only,
                    "p_value": mcnemar_exact(reference_only, condition_only),
                }
            )
    return _with_holm(ordered(pd.DataFrame(rows)))


def cochran_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Cochran's Q across the formats (every condition but `no_kg`) on the questions answered in all of them."""
    rows = []
    for group, rows_of_group in frame.groupby(TEST_COLUMNS, sort=False):
        hits = _hit_matrix(rows_of_group).drop(columns=Condition.NO_KG.value, errors="ignore").dropna()
        if hits.shape[1] < 2 or hits.empty:
            continue
        statistic, p_value = cochran_q(hits.to_numpy())
        rows.append(
            {
                **dict(zip(TEST_COLUMNS, group, strict=True)),
                "conditions": " ".join(map(str, hits.columns)),
                "questions": len(hits),
                "q": statistic,
                "df": hits.shape[1] - 1,
                "p_value": p_value,
            }
        )
    return _with_holm(ordered(pd.DataFrame(rows)))


def _hit_matrix(rows: pd.DataFrame) -> pd.DataFrame:
    """Strict Hits@1 as questions x conditions (NaN where a unit is missing), conditions in canonical order."""
    matrix = rows.pivot(index="question_id", columns="condition", values="hits_at_1")
    return matrix[ordered(pd.DataFrame({"condition": matrix.columns}))["condition"].tolist()]


def _with_holm(table: pd.DataFrame) -> pd.DataFrame:
    """The table with `p_holm`: Holm's correction over the tests of each benchmark and setting."""
    if table.empty:
        return table
    table["p_holm"] = table.groupby(FAMILY_COLUMNS, sort=False)["p_value"].transform(
        lambda p_values: pd.Series(holm(list(p_values)), index=p_values.index)
    )
    return table
