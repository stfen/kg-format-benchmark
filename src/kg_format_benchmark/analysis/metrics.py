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
    """Percentile CI of the seed-balanced mean, resampling whole clusters (questions) with replacement.

    `cluster_values` is clusters x statistics, or clusters x seeds x statistics with NaN where a cluster lacks a
    seed. Every resample is averaged as the reported score is: over the clusters of each seed, then over the seeds
    (those it has clusters of). Every statistic uses the same resamples; the same input and seed always give the
    same interval.
    """
    values = np.asarray(cluster_values, dtype=float)
    if values.ndim < 3:
        values = values.reshape(len(values), 1, -1)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(resamples, len(values)))
    draws = np.zeros((resamples, len(values)))
    np.add.at(draws, (np.arange(resamples)[:, None], indices), 1)
    present = ~np.isnan(values)
    counts = np.tensordot(draws, present.astype(float), axes=1)
    sums = np.tensordot(draws, np.where(present, values, 0.0), axes=1)
    seed_means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    means = np.nanmean(seed_means, axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail], axis=0)
    return low, high


def cell_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per cell and score: mean over seeds, spread across seeds, and a 95% CI from a question bootstrap.

    The bootstrap resamples questions, each with all its seeds, and recomputes the reported mean, so the interval
    covers question sampling while the seeds (distractors and triple order, D4/D16) are averaged.
    """
    rows = []
    for cell, group in frame.groupby(CELL_COLUMNS, sort=False):
        per_seed = group.groupby("seed")[list(SCORE_COLUMNS)].mean()
        per_question = group.groupby(["question_id", "seed"])[list(SCORE_COLUMNS)].mean().unstack("seed")
        panel = per_question.to_numpy().reshape(len(per_question), len(SCORE_COLUMNS), -1)
        low, high = cluster_bootstrap_ci(panel.transpose(0, 2, 1))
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
