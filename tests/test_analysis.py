import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from kg_format_benchmark.analysis.curves import equal_token_budget, noise_curves, with_capping
from kg_format_benchmark.analysis.frame import IncompatibleRunsError, load_predictions, prediction_frame
from kg_format_benchmark.analysis.metrics import cell_metrics, cluster_bootstrap_ci
from kg_format_benchmark.analysis.paired import cochran_q, cochran_table, holm, mcnemar_exact, mcnemar_table
from kg_format_benchmark.analysis.ranks import FORMATS_AXIS, SEEDS_AXIS, kendall_tau, rank_stability
from kg_format_benchmark.analysis.regression import GEE_METHOD, MIXED, hit_models
from kg_format_benchmark.analysis.replies import ReplyClass, classify_reply, reply_class_table, with_reply_classes
from kg_format_benchmark.analysis.report import REPORT_FILE, SECTIONS, format_value
from kg_format_benchmark.analysis.thinking import thinking_table
from kg_format_benchmark.benchmarks.jsonl import write_slice
from kg_format_benchmark.cli import build_parser
from kg_format_benchmark.cli.commands import analyze_command
from kg_format_benchmark.main import main
from kg_format_benchmark.models.questions.open_question import OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation, Variant, materialize, subgraph_sha256
from kg_format_benchmark.pipeline.run_dir import RunDirectory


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


def test_the_interval_of_an_incomplete_run_is_for_the_reported_seed_balanced_mean():
    rows = [record("q0", "json", 0, seed=0), record("q1", "json", 1, seed=0)]
    rows += [record(f"q{number}", "json", 1, seed=1) for number in range(100)]
    table = cell_metrics(prediction_frame(rows))
    hits = table[table["metric"] == "hits_at_1"].iloc[0]
    assert hits["mean"] == pytest.approx(0.75)  # seed 0: 1 of 2, seed 1: 100 of 100
    assert (hits["ci_low"], hits["ci_high"]) == (0.5, 1.0)  # a mean per question would give about 0.99-1.0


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


# --- regression -----------------------------------------------------------------------------------


def regression_rows():
    """40 questions, 2 models, 2 seeds: json answers about 70% of the units, edge_list about 30%."""
    return [
        record(f"q{number}", condition, (number * 7 + seed * 3 + model_index) % 10 < solved, model=f"m{model_index}", seed=seed)
        for number in range(40)
        for condition, solved in (("edge_list", 3), ("json", 7))
        for model_index in (0, 1)
        for seed in (0, 1)
    ]


def test_mixed_model_estimates_the_condition_effect_against_the_reference():
    table = hit_models(prediction_frame(regression_rows()), reference="edge_list")
    assert set(table["method"]) == {MIXED}
    assert table["formula"].iloc[0] == "hit ~ condition * model + (1 | question) + (1 | seed)"
    terms = dict(zip(table["term"], table["estimate"], strict=True))
    assert terms["condition[T.json]"] > 0
    assert {"sd(question)", "sd(seed)"} <= set(terms)


def test_gee_is_used_when_the_mixed_model_does_not_converge(monkeypatch):
    def not_converging(self, *args, **kwargs):
        warnings.warn("VB fitting did not converge", ConvergenceWarning, stacklevel=2)

    monkeypatch.setattr(BinomialBayesMixedGLM, "fit_vb", not_converging)
    table = hit_models(prediction_frame(regression_rows()), reference="edge_list")
    assert set(table["method"]) == {GEE_METHOD}
    estimates = dict(zip(table["term"], table["estimate"], strict=True))
    p_values = dict(zip(table["term"], table["p_value"], strict=True))
    assert estimates["condition[T.json]"] > 0
    assert 0 <= p_values["condition[T.json]"] < 0.05


# --- rank stability -------------------------------------------------------------------------------


def test_kendall_tau_over_the_shared_models():
    tau, _, models = kendall_tau({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 3, "c": 2, "d": 5})
    assert models == 3
    assert tau == pytest.approx(1 / 3)  # 2 concordant pairs, 1 discordant
    assert math.isnan(kendall_tau({"a": 1}, {"a": 2})[0])


def test_rank_stability_compares_format_pairs_and_seed_pairs():
    solved = {"edge_list": {"m1": 4, "m2": 2, "m3": 0}, "json": {"m1": 0, "m2": 2, "m3": 4}}  # json reverses the ranking
    rows = [
        record(f"q{number}", condition, number < count, model=model, seed=seed)
        for condition, counts in solved.items()
        for model, count in counts.items()
        for seed in (0, 1)
        for number in range(4)
    ]
    table = rank_stability(prediction_frame(rows))
    formats = table[table["axis"] == FORMATS_AXIS]
    seeds = table[table["axis"] == SEEDS_AXIS]
    assert formats[["first", "second", "models"]].values.tolist() == [["edge_list", "json", 3]]
    assert formats["tau"].tolist() == pytest.approx([-1.0])
    assert seeds["within"].tolist() == ["edge_list", "json"]
    assert seeds["tau"].tolist() == pytest.approx([1.0, 1.0])


# --- noise curves and equal token budget ----------------------------------------------------------


def test_capping_compares_the_distractors_shown_with_those_asked_for():
    rows = [
        record("q1", "json", 0, noise="r2", evidence_triples=2, distractor_triples=3),  # asked for 4: capped
        record("q2", "json", 1, noise="r2", evidence_triples=2, distractor_triples=4),
        record("q3", "json", 1, evidence_triples=2, distractor_triples=38),
    ]
    frame = with_capping(prediction_frame(rows))
    assert frame["real_ratio"].tolist() == pytest.approx([1.5, 2.0, 19.0])
    assert frame["capped"].tolist()[:2] == [1.0, 0.0]
    assert math.isnan(frame["capped"].iloc[2])


def test_noise_curves_report_real_ratio_and_capped_questions():
    rows = [
        record("q1", "json", 0, noise="r2", evidence_triples=2, distractor_triples=3),
        record("q2", "json", 1, noise="r2", evidence_triples=2, distractor_triples=4),
        record("q1", "json", 1, noise="r0", evidence_triples=2, distractor_triples=0),
        record("q2", "json", 1, noise="r0", evidence_triples=2, distractor_triples=0),
        record("q1", "json", 1, evidence_triples=2, distractor_triples=38),  # main grid: not on the curve
    ]
    table = noise_curves(prediction_frame(rows))
    assert table["noise"].tolist() == ["r0", "r2"]
    level = table.iloc[1]
    assert (level["ratio"], level["real_ratio"]) == (2.0, pytest.approx(1.75))
    assert (level["questions"], level["capped_questions"]) == (2, 1)
    assert (level["hits_at_1"], level["hits_at_1_uncapped"]) == (0.5, 1.0)


def test_equal_token_budget_reads_each_format_at_the_reference_lengths():
    points = {"edge_list": {"r0": (100, 0), "r2": (200, 1)}, "json": {"r0": (150, 0), "r2": (350, 1)}}
    rows = [
        record("q1", condition, hit, noise=noise, prompt_tokens=tokens)
        for condition, levels in points.items()
        for noise, (tokens, hit) in levels.items()
    ]
    rows.append(record("q1", "no_kg", 0, noise="r0", prompt_tokens=50))
    table = equal_token_budget(prediction_frame(rows), reference="edge_list")
    json_rows = table[table["condition"] == "json"]
    assert json_rows["budget_tokens"].tolist() == [100, 200]
    assert math.isnan(json_rows["hits_at_1"].iloc[0])  # below json's shortest prompt: not extrapolated
    assert json_rows["hits_at_1"].iloc[1] == pytest.approx(0.25)
    assert table.loc[table["condition"] == "edge_list", "hits_at_1"].tolist() == [0.0, 1.0]
    assert "no_kg" not in set(table["condition"])


# --- reply classes --------------------------------------------------------------------------------

QUESTION = OpenQuestion(
    id="q1",
    text="Which genre are the films of Writer A?",
    q_entities=("Writer A",),
    evidence=(Triple("Writer A", "wrote", "Film B"), Triple("Film B", "has_genre", "Drama_Film")),
    distractor_pool=(Triple("Film B", "released_in", "1999"), Triple("Film E", "directed_by", "Person F")),
    answers=("Drama_Film",),
)


def test_classify_reply_cases():
    shown = QUESTION.evidence + QUESTION.distractor_pool
    assert classify_reply(["drama film"], True, shown) == ReplyClass.GOLD
    assert classify_reply(["The Film B"], False, shown) == ReplyClass.CONTEXT_ENTITY  # normalized as the scorer does
    assert classify_reply(["comedy", "film b"], False, shown) == ReplyClass.OUTSIDE  # only the first answer counts
    assert classify_reply([], False, shown) == ReplyClass.EMPTY
    assert classify_reply(["film b"], False, ()) == ReplyClass.OUTSIDE


def reply_record(condition, hit, parsed, *, ablation="none", **fields):
    """A prediction row of `QUESTION` with the given first-answer correctness and parsed answers."""
    return record("q1", condition, hit, ablation=ablation, parsed=parsed, gold=["Drama_Film"], **fields)


def test_reply_classes_are_rebuilt_from_the_slice():
    rows = [
        reply_record("json", 1, ["drama film"]),
        reply_record("edge_list", 0, ["film b"]),
        reply_record("turtle", 0, ["comedy"]),
        reply_record("natural_language", 0, []),
        reply_record("no_kg", 0, ["film b"]),  # no facts shown, so not copied from them
        reply_record("json", 0, ["film b"], ablation=Ablation.DROP_ANSWER_HOP.value),
    ]
    frame = with_reply_classes(prediction_frame(rows), {("BioStrat-QA", "q1"): QUESTION})
    assert frame["reply_class"].tolist() == ["gold", "context_entity", "outside", "empty", "outside", "context_entity"]
    assert frame["answer_in_context"].tolist() == [True, True, True, True, True, False]


def test_replies_that_cannot_be_rebuilt_stay_unclassified():
    legacy = reply_record("json", 1, ["drama film"])
    for field in ("variant", "subgraph_seed", "noise", "ablation"):
        del legacy[field]
    shown = materialize(QUESTION, Variant(0, FILL_TO_40, "none"))
    rows = [
        legacy,
        reply_record("edge_list", 1, ["drama film"], subgraph_sha256=subgraph_sha256(shown)),
        reply_record("turtle", 1, ["drama film"], subgraph_sha256="changed since the run"),
        {**reply_record("json", 1, ["drama film"]), "question_id": "not in the slice"},
    ]
    frame = with_reply_classes(prediction_frame(rows), {("BioStrat-QA", "q1"): QUESTION})
    assert frame["reply_class"].isna().tolist() == [True, False, True, True]
    assert frame["reply_class"].iloc[1] == "gold"


def test_reply_class_table_gives_the_share_of_each_class():
    rows = [
        {**reply_record("json", hit, parsed), "question_id": question_id}
        for question_id, hit, parsed in (("q1", 1, ["drama film"]), ("q2", 0, ["film b"]), ("q3", 0, []), ("q4", 0, ["x"]))
    ]
    questions = {("BioStrat-QA", f"q{number}"): QUESTION for number in range(1, 5)}
    table = reply_class_table(with_reply_classes(prediction_frame(rows), questions))
    row = table.iloc[0]
    assert row["replies"] == 4
    assert [row[reply_class.value] for reply_class in ReplyClass] == [0.25, 0.25, 0.25, 0.25]
    assert (row["answer_in_context"], row["hits_at_1"]) == (1.0, 0.25)


# --- thinking -------------------------------------------------------------------------------------


def test_thinking_table_counts_stops_and_loop_rate():
    stops = [("loop", 0), ("closed", 1), ("closed", 1), ("budget", 0)]
    rows = [
        record(f"q{number}", "json", hit, thinking_stop=stop, reasoning_tokens=10, reasoning_tokens_generated=20)
        for number, (stop, hit) in enumerate(stops)
    ]
    rows.append(record("q9", "turtle", 1))  # no thinking block
    table = thinking_table(prediction_frame(rows))
    row = table.iloc[0]
    assert table["condition"].tolist() == ["json"]
    assert (row["replies"], row["loop_rate"]) == (4, 0.25)
    assert (row["thinking_closed"], row["thinking_budget"], row["thinking_loop"]) == (2, 1, 1)
    assert (row["hits_at_1_looped"], row["hits_at_1_not_looped"]) == (0.0, pytest.approx(2 / 3))
    assert row["reasoning_tokens_generated"] == 20


def test_thinking_stop_of_runs_before_the_loop_guard_comes_from_thinking_forced():
    rows = [
        record("q1", "json", 1, reasoning_tokens=10, thinking_forced=1),
        record("q2", "json", 1, reasoning_tokens=10, thinking_forced=0),
        record("q3", "json", 1),
    ]
    stops = prediction_frame(rows)["thinking_stop"].tolist()
    assert stops[:2] == ["budget", "closed"]
    assert pd.isna(stops[2])


# --- report and CLI -------------------------------------------------------------------------------


def test_analyze_options():
    args = build_parser().parse_args(["analyze", "runs/a", "runs/b", "--out", "reports/x"])
    assert (args.handler, args.run_dirs, args.out) == (analyze_command, [Path("runs/a"), Path("runs/b")], Path("reports/x"))
    assert (args.reference, args.slices_dir) == ("edge_list", Path("data/slices"))
    assert build_parser().parse_args(["analyze", "runs/a", "--out", "x", "--reference", "json"]).reference == "json"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["analyze", "runs/a", "--out", "x", "--reference", "no_kg"])


def synthetic_run(path):
    """A run folder with an old-style `predictions.jsonl`: 6 questions x 2 models x `no_kg`, `edge_list`, `json`."""
    hits = {"no_kg": lambda number: 0, "edge_list": lambda number: number % 2, "json": lambda number: int(number % 3 != 0)}
    rows = [
        record(f"q{number}", condition, hit(number) if model == "m1" else 1 - hit(number), model=model, gold=["Drama_Film"])
        for number in range(1, 7)
        for model in ("m1", "m2")
        for condition, hit in hits.items()
    ]
    path.mkdir()
    (path / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_analyze_writes_every_table_and_the_report(tmp_path, capsys):
    run = synthetic_run(tmp_path / "run")
    write_slice(tmp_path / "slices" / "BioStrat-QA.jsonl", [QUESTION])
    out = tmp_path / "report"
    main(["analyze", str(run), "--out", str(out), "--slices-dir", str(tmp_path / "slices")])
    assert str(out / REPORT_FILE) in capsys.readouterr().out
    assert {path.stem for path in out.glob("*.csv")} == set(SECTIONS)
    report = (out / REPORT_FILE).read_text()
    assert all(f"## {title}" in report for title, _ in SECTIONS.values())
    mcnemar = pd.read_csv(out / "mcnemar.csv")
    assert sorted(mcnemar["condition"].unique()) == ["json", "no_kg"]
    assert set(mcnemar["reference"]) == {"edge_list"}
    assert len(pd.read_csv(out / "cells.csv")) == 2 * 3 * 4  # models x conditions x scores
    assert pd.read_csv(out / "reply_classes.csv")["replies"].sum() == 2 * 3  # only q1 is in the slice


def test_analyze_refuses_folders_without_predictions(tmp_path):
    (tmp_path / "empty").mkdir()
    for folder in ("empty", "missing"):
        with pytest.raises(SystemExit, match="kgfb analyze: error"):
            main(["analyze", str(tmp_path / folder), "--out", str(tmp_path / "report")])


def run_with_order(path, order):
    """A run folder with one prediction whose row names `order`, or has no triple order if it is None."""
    path.mkdir()
    fields = {} if order is None else {"triple_order": order}
    row = record("q1", "json", 1, **fields)
    (path / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("first_order", ["as_built", None])
def test_analyze_refuses_runs_with_different_triple_orders(tmp_path, first_order):
    first = run_with_order(tmp_path / "first", first_order)
    second = run_with_order(tmp_path / "second", "grouped_by_subject")
    with pytest.raises(SystemExit) as stopped:
        main(["analyze", str(first), str(second), "--out", str(tmp_path / "report")])
    message = str(stopped.value)
    assert f"{first}: as_built" in message
    assert f"{second}: grouped_by_subject" in message
    assert not (tmp_path / "report").exists()


def test_runs_with_the_same_triple_order_are_pooled(tmp_path):
    without_field = run_with_order(tmp_path / "first", None)
    as_built = run_with_order(tmp_path / "second", "as_built")
    assert len(load_predictions([RunDirectory(without_field), RunDirectory(as_built)])) == 1


def run_with_settings(path, *, limit=None, slice_sha256="same", condition="json", **generation):
    """A run folder with one prediction, a saved config with these generation settings, and a manifest."""
    run_with_order(path, "as_built")
    model = {"name": "Qwen/Qwen3.5-2B", "thinking": True}
    benchmarks = {"BioStrat-QA": {"limit": limit}}
    config = {"name": "t", "benchmarks": benchmarks, "models": [model], "conditions": [condition], "generation": generation}
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = {"slices": {"BioStrat-QA": {"sha256": slice_sha256, "aliases": None}}}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return RunDirectory(path)


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"thinking_max_new_tokens": 512}, "thinking_max_new_tokens"),
        ({"max_new_tokens": 96}, "max_new_tokens of Qwen/Qwen3.5-2B[+]thinking"),
        ({"loop_guard": {"enabled": False}}, "loop_guard"),
        ({"backend": "hf_batched", "batch_size": 4}, "backend"),
        ({"slice_sha256": "other"}, "BioStrat-QA slice"),
    ],
)
def test_runs_with_other_settings_or_inputs_are_not_pooled(tmp_path, changed, named):
    settings: dict[str, Any] = {"loop_guard": {"enabled": True}}
    first = run_with_settings(tmp_path / "first", **settings)
    second = run_with_settings(tmp_path / "second", **(settings | changed))
    with pytest.raises(IncompatibleRunsError, match=named):
        load_predictions([first, second])


def test_runs_that_differ_only_in_what_they_ask_are_pooled(tmp_path):
    first = run_with_settings(tmp_path / "first", limit=1, condition="json")
    second = run_with_settings(tmp_path / "second", limit=5, condition="turtle")
    assert len(load_predictions([first, second])) == 1


def test_analyze_reports_duplicates_with_different_replies(tmp_path, capsys):
    paths = [tmp_path / "first", tmp_path / "second"]
    for path, reply in zip(paths, ("Drama", "Comedy"), strict=True):
        path.mkdir()
        (path / "predictions.jsonl").write_text(
            json.dumps(record("q1", "json", 1, reply=reply, gold=["Drama_Film"])) + "\n", encoding="utf-8"
        )
    write_slice(tmp_path / "slices" / "BioStrat-QA.jsonl", [QUESTION])
    main(["analyze", *map(str, paths), "--out", str(tmp_path / "report"), "--slices-dir", str(tmp_path / "slices")])
    assert "1 duplicate generations, 1 with different replies" in capsys.readouterr().err


def test_format_value_for_markdown():
    values = (float("nan"), None, 0.12345, 1234.5, 0.00002, 0.0, 3, "a|b")
    expected = ["-", "-", "0.123", "1234", "2.0e-05", "0.000", "3", "a\\|b"]
    assert [format_value(value) for value in values] == expected
