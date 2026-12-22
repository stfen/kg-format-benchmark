"""Scores per cell (benchmark x setting x model x condition): mean over seeds, spread across seeds, bootstrap CI."""

import numpy as np
import pandas as pd

from kg_format_benchmark.analysis.frame import CELL_COLUMNS, SCORE_COLUMNS, ordered

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95


def cluster_bootstrap_ci(
    cluster_values: np.ndarray,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile CI of the mean, resampling whole clusters (questions) with replacement.

    `cluster_values` has one row per cluster and one column per statistic; every statistic uses the same
    resamples. The same input and seed always give the same interval.
    """
    values = np.asarray(cluster_values, dtype=float).reshape(len(cluster_values), -1)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail], axis=0)
    return low, high


def cell_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per cell and score: mean over seeds, spread across seeds, and a 95% CI from a question bootstrap.

    The bootstrap resamples questions; a question's value is its mean over the seeds it has, so the
    interval covers question sampling while the seeds (distractors and triple order, D4/D16) are averaged.
    """
    rows = []
    for cell, group in frame.groupby(CELL_COLUMNS, sort=False):
        per_seed = group.groupby("seed")[list(SCORE_COLUMNS)].mean()
        per_question = group.groupby("question_id")[list(SCORE_COLUMNS)].mean().sort_index()
        low, high = cluster_bootstrap_ci(per_question.to_numpy())
        prompt_tokens = group["prompt_tokens"].mean()
        for position, metric in enumerate(SCORE_COLUMNS):
            seed_means = per_seed[metric]
            rows.append(
                {
                    **dict(zip(CELL_COLUMNS, cell, strict=True)),
                    "metric": metric,
                    "questions": len(per_question),
                    "seeds": len(per_seed),
                    "mean": seed_means.mean(),
                    "seed_sd": seed_means.std(ddof=1),
                    "seed_min": seed_means.min(),
                    "seed_max": seed_means.max(),
                    "ci_low": low[position],
                    "ci_high": high[position],
                    "prompt_tokens": prompt_tokens,
                }
            )
    return ordered(pd.DataFrame(rows))
