"""Rank stability (RQ4): do the model rankings survive a change of format, compared with a change of seed?

Per benchmark and setting, Kendall's tau-b between the models' Hits@1 under every pair of conditions (seeds
averaged), and between every pair of seeds within one condition. Seed pairs show how much a ranking moves by chance
(other distractors and triple order); format pairs that move it more show the format changing the comparison.
"""

from collections.abc import Mapping
from itertools import combinations
from typing import cast

import pandas as pd
from scipy.stats import kendalltau

from kg_format_benchmark.analysis.frame import SETTING_COLUMNS, condition_rank

FORMATS_AXIS = "formats"
SEEDS_AXIS = "seeds"
MEAN_OVER_SEEDS = "mean over seeds"


def kendall_tau(first: Mapping[str, float], second: Mapping[str, float]) -> tuple[float, float, int]:
    """Kendall's tau-b, its p-value and the number of models, over the models scored in both rankings.

    NaN for fewer than two shared models or a ranking without any difference.
    """
    models = sorted(set(first) & set(second))
    if len(models) < 2:
        return float("nan"), float("nan"), len(models)
    # scipy's stub does not type the result; it is a (statistic, p-value) pair
    tau, p_value = cast(tuple[float, float], kendalltau([first[model] for model in models], [second[model] for model in models]))
    return float(tau), float(p_value), len(models)


def rank_stability(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of rankings that share at least two models; `axis` says whether formats or seeds differ."""
    rows = []
    for setting, group in frame.groupby(SETTING_COLUMNS, sort=False):
        per_seed = group.groupby(["condition", "seed", "model"])["hits_at_1"].mean()
        per_condition = per_seed.groupby(["condition", "model"]).mean()
        conditions = sorted(per_condition.index.unique("condition"), key=lambda condition: (condition_rank(condition), condition))
        keys = dict(zip(SETTING_COLUMNS, setting, strict=True))
        for first, second in combinations(conditions, 2):
            rows.append(_pair(keys, FORMATS_AXIS, MEAN_OVER_SEEDS, first, second, per_condition[first], per_condition[second]))
        for condition in conditions:
            scores = per_seed[condition]
            for first, second in combinations(sorted(scores.index.unique("seed")), 2):
                rows.append(_pair(keys, SEEDS_AXIS, condition, first, second, scores[first], scores[second]))
    table = pd.DataFrame(rows)
    return table[table["models"] >= 2].reset_index(drop=True) if not table.empty else table


def _pair(
    keys: Mapping[str, object],
    axis: str,
    within: str,
    first: str,
    second: str,
    first_scores: pd.Series,
    second_scores: pd.Series,
) -> dict[str, object]:
    """One row of the rank-stability table."""
    tau, p_value, models = kendall_tau(_scores_by_model(first_scores), _scores_by_model(second_scores))
    return {
        **keys,
        "axis": axis,
        "within": within,
        "first": first,
        "second": second,
        "models": models,
        "tau": tau,
        "p_value": p_value,
    }


def _scores_by_model(scores: pd.Series) -> dict[str, float]:
    """Model -> Hits@1 from a series indexed by model, leaving out models without a score."""
    return {str(model): float(score) for model, score in scores.dropna().items()}
