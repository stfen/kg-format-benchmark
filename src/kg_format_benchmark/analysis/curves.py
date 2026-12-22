"""Hits@1 as a function of noise and of prompt length: noise curves (D5, D15) and Hits@1 at equal token budget.

Noise curves use the noise levels `r{ratio}` without ablation. A question whose distractor pool is smaller than a
level asks for is capped (D15): it gets the whole pool, so its real ratio `distractor_triples / evidence_triples`
is below the nominal one. The curves report the mean real ratio, the number of capped questions and Hits@1 with and
without them.
"""

import numpy as np
import pandas as pd

from kg_format_benchmark.analysis.frame import mean_over_seeds, noise_rank, ordered
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.variants import RATIO_PREFIX, Ablation, distractor_count

CURVE_COLUMNS = ["benchmark", "model", "condition", "noise"]


def with_capping(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with `real_ratio` (distractors per evidence triple shown) and `capped` (fewer distractors than asked).

    `capped` is 1.0 or 0.0 for the ratio levels, from the row's own evidence and distractor counts, else NaN.
    """
    evidence = frame["evidence_triples"]
    real_ratio = frame["distractor_triples"] / evidence.where(evidence > 0)
    is_ratio = frame["noise"].str.startswith(RATIO_PREFIX) & evidence.notna() & frame["distractor_triples"].notna()
    requested = [
        distractor_count(noise, int(count)) if ratio else np.nan
        for noise, count, ratio in zip(frame["noise"], evidence, is_ratio, strict=True)
    ]
    capped = (frame["distractor_triples"] < pd.Series(requested, index=frame.index)).astype(float).where(is_ratio)
    return frame.assign(real_ratio=real_ratio, capped=capped)


def noise_curves(frame: pd.DataFrame) -> pd.DataFrame:
    """Per benchmark, model, condition and ratio level: nominal and mean real ratio, capped questions and Hits@1.

    `hits_at_1` is over all questions, `hits_at_1_uncapped` over the questions that got all the distractors asked for.
    """
    rows = with_capping(frame)
    rows = rows[rows["capped"].notna() & (rows["ablation"] == Ablation.NONE)]
    table = []
    for curve, group in rows.groupby(CURVE_COLUMNS, sort=False):
        uncapped = group[group["capped"] == 0]
        table.append(
            {
                **dict(zip(CURVE_COLUMNS, curve, strict=True)),
                "ratio": noise_rank(str(curve[3])),
                "real_ratio": group["real_ratio"].mean(),
                "questions": group["question_id"].nunique(),
                "capped_questions": group.loc[group["capped"] == 1, "question_id"].nunique(),
                "hits_at_1": mean_over_seeds(group, "hits_at_1"),
                "hits_at_1_uncapped": mean_over_seeds(uncapped, "hits_at_1") if len(uncapped) else np.nan,
                "prompt_tokens": group["prompt_tokens"].mean(),
            }
        )
    return ordered(pd.DataFrame(table))


def equal_token_budget(frame: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Hits@1 of every format at the prompt lengths the reference format has at each noise level.

    Each format's points (mean prompt tokens, Hits@1) over the noise levels without ablation form a curve; it is
    read at the reference's token count by linear interpolation, never extrapolated (NaN outside the format's
    range). A format needs at least two noise levels for a curve, unless a budget falls exactly on one of its points.
    """
    rows = frame[(frame["ablation"] == Ablation.NONE) & (frame["condition"] != Condition.NO_KG)]
    points = (
        rows.groupby([*CURVE_COLUMNS, "seed"], sort=False)
        .agg(tokens=("prompt_tokens", "mean"), hits=("hits_at_1", "mean"))
        .groupby(CURVE_COLUMNS, sort=False)
        .mean()
        .reset_index()
    )
    table = []
    for (benchmark, model), group in points.groupby(["benchmark", "model"], sort=False):
        budgets = group[group["condition"] == reference].sort_values("tokens")
        for condition, curve in group.groupby("condition", sort=False):
            curve = curve.sort_values("tokens")
            for budget_noise, budget_tokens in zip(budgets["noise"], budgets["tokens"].to_numpy(dtype=float), strict=True):
                table.append(
                    {
                        "benchmark": benchmark,
                        "model": model,
                        "budget_noise": budget_noise,
                        "budget_tokens": budget_tokens,
                        "condition": condition,
                        "levels": len(curve),
                        "hits_at_1": _read_curve(curve["tokens"].to_numpy(), curve["hits"].to_numpy(), float(budget_tokens)),
                    }
                )
    return ordered(pd.DataFrame(table))


def _read_curve(tokens: np.ndarray, hits: np.ndarray, budget: float) -> float:
    """Linear interpolation of Hits@1 at `budget` tokens; NaN outside the measured range."""
    if np.isnan(budget) or not len(tokens) or budget < tokens.min() or budget > tokens.max():
        return float("nan")
    return float(np.interp(budget, tokens, hits))
