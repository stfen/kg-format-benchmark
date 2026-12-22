import math

import numpy as np
import pytest

from kg_format_benchmark.analysis.frame import prediction_frame
from kg_format_benchmark.analysis.metrics import cell_metrics, cluster_bootstrap_ci
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation, Variant


def record(question_id, condition, hit, *, model="m", seed=0, noise=FILL_TO_40, ablation="none", **fields):
    """A successful synthetic prediction row of BioStrat-QA with a 0/1 strict score."""
    return {
        "benchmark": "BioStrat-QA",
        "question_id": question_id,
        "variant": Variant(seed, noise, ablation).id,
        "model": model,
        "condition": condition,
        "subgraph_seed": seed,
        "noise": noise,
        "ablation": ablation,
        "error": None,
        "hits_at_1": float(hit),
        "f1": float(hit),
        "parsed": ["answer"] if hit else ["other"],
        "prompt_tokens": 100,
        **fields,
    }


# --- loading --------------------------------------------------------------------------------------


def test_rows_from_before_variants_and_aliases_get_defaults():
    old = record("q1", "json", 1)
    for field in ("variant", "subgraph_seed", "noise", "ablation"):
        del old[field]
    frame = prediction_frame([old])
    row = frame.iloc[0]
    assert (row["variant"], row["seed"], row["noise"], row["ablation"]) == ("v1", "v1", FILL_TO_40, Ablation.NONE)
    assert row["hits_at_1_alias"] == 1.0
    assert row["f1_alias"] == 1.0
    assert math.isnan(row["evidence_triples"])


def test_failed_units_are_left_out_unless_retried_successfully():
    failed = {**record("q1", "json", 0), "error": "out of memory", "hits_at_1": None, "f1": None}
    retried = record("q1", "json", 1)
    other_failed = {**record("q2", "json", 0), "error": "out of memory", "hits_at_1": None, "f1": None}
    frame = prediction_frame([failed, retried, other_failed])
    assert frame["question_id"].tolist() == ["q1"]
    assert frame["hits_at_1"].tolist() == [1.0]


def test_seed_comes_from_the_record():
    frame = prediction_frame([record("q1", "json", 1, seed=2)])
    assert frame["seed"].tolist() == ["2"]


# --- per-cell metrics and bootstrap ---------------------------------------------------------------


def test_bootstrap_is_deterministic_for_a_seed():
    values = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    first = cluster_bootstrap_ci(values)
    second = cluster_bootstrap_ci(values)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    other_seed = cluster_bootstrap_ci(values, resamples=50, seed=1)
    same_seed = cluster_bootstrap_ci(values, resamples=50, seed=0)
    assert not (np.array_equal(other_seed[0], same_seed[0]) and np.array_equal(other_seed[1], same_seed[1]))


def test_bootstrap_interval_contains_the_mean_and_is_degenerate_for_constant_values():
    values = np.array([[1.0, 0.5]] * 5 + [[0.0, 0.5]] * 5)
    low, high = cluster_bootstrap_ci(values)
    assert low[0] < 0.5 < high[0]
    assert low[1] == high[1] == 0.5


def test_cell_metrics_average_over_seeds_and_report_their_spread():
    rows = [
        # seed 0: 2 of 2 right, seed 1: 1 of 2 right
        record("q1", "json", 1, seed=0),
        record("q2", "json", 1, seed=0),
        record("q1", "json", 1, seed=1),
        record("q2", "json", 0, seed=1),
    ]
    table = cell_metrics(prediction_frame(rows))
    hits = table[table["metric"] == "hits_at_1"].iloc[0]
    assert hits["mean"] == pytest.approx(0.75)
    assert hits["seed_sd"] == pytest.approx(math.sqrt(0.125))
    assert (hits["seed_min"], hits["seed_max"]) == (0.5, 1.0)
    assert (hits["questions"], hits["seeds"]) == (2, 2)
    assert 0.5 <= hits["ci_low"] <= hits["ci_high"] <= 1.0
    assert set(table["metric"]) == {"hits_at_1", "hits_at_1_alias", "f1", "f1_alias"}
