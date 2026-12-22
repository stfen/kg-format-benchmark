import math

import numpy as np
import pytest

from kg_format_benchmark.analysis.frame import prediction_frame
from kg_format_benchmark.analysis.metrics import cell_metrics, cluster_bootstrap_ci
from kg_format_benchmark.analysis.paired import cochran_q, cochran_table, holm, mcnemar_exact, mcnemar_table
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


# --- paired tests ---------------------------------------------------------------------------------


def test_exact_mcnemar_by_hand():
    # 1 vs 6 discordant pairs: p = 2 * P(X <= 1 | n = 7, 1/2) = 2 * (1 + 7) / 128
    assert mcnemar_exact(1, 6) == pytest.approx(0.125)
    assert mcnemar_exact(6, 1) == pytest.approx(0.125)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0


def test_cochran_q_by_hand():
    hits = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 0]])
    statistic, p_value = cochran_q(hits)
    # Q = (k - 1) (k * sum C^2 - N^2) / (k N - sum R^2) = 2 (3 * 26 - 64) / (24 - 18); chi2 with 2 df: exp(-Q / 2)
    assert statistic == pytest.approx(28 / 6)
    assert p_value == pytest.approx(math.exp(-28 / 12))
    assert cochran_q(np.array([[1, 1], [0, 0]])) == (0.0, 1.0)


def test_holm_is_step_down_and_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_mcnemar_table_pairs_each_condition_with_the_reference():
    reference_hits = [1, 0, 0, 0, 0, 0, 0]  # question 0 only the reference gets right, 1-6 only json
    rows = [record(f"q{number}", "edge_list", hit) for number, hit in enumerate(reference_hits)]
    rows += [record(f"q{number}", "json", 1 - hit) for number, hit in enumerate(reference_hits)]
    rows += [record(f"q{number}", "no_kg", 0) for number in range(7)]
    table = mcnemar_table(prediction_frame(rows), reference="edge_list")
    assert table["condition"].tolist() == ["no_kg", "json"]
    json_row = table[table["condition"] == "json"].iloc[0]
    assert (json_row["reference_only"], json_row["condition_only"], json_row["questions"]) == (1, 6, 7)
    assert json_row["p_value"] == pytest.approx(0.125)
    assert json_row["p_holm"] == pytest.approx(0.25)


def test_cochran_table_leaves_out_no_kg_and_incomplete_questions():
    rows = [record(f"q{number}", condition, hit) for number, hit in enumerate([1, 1, 0]) for condition in ("json", "turtle")]
    rows += [record("q0", "no_kg", 0), record("q9", "json", 1)]
    table = cochran_table(prediction_frame(rows))
    assert table["conditions"].tolist() == ["json turtle"]
    assert table["questions"].tolist() == [3]
    assert table["p_value"].tolist() == [1.0]
