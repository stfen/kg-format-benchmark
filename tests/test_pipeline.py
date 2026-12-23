import json
import multiprocessing
import os
import shutil
import signal
import time
from dataclasses import replace
from datetime import datetime, timedelta
from typing import ClassVar

import pytest
import torch
import yaml
from pydantic import ValidationError

from kg_format_benchmark.aliases import AliasEntry, write_aliases
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import write_slice
from kg_format_benchmark.llm import LLM, Generation
from kg_format_benchmark.llm.loops import LoopGuard
from kg_format_benchmark.main import main
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import MissingTemplateError
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import FILL_TO_40, LEGACY_VARIANT_ID, Ablation, Variant
from kg_format_benchmark.pipeline import (
    RunDirectory,
    describe_question,
    load_config,
    run,
    start_run,
    summarize,
)
from kg_format_benchmark.pipeline.canary import canary_file_name
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig, SubgraphSettings, dump_config
from kg_format_benchmark.pipeline.locks import STALE_SECONDS, ModelLock, lock_file_name, read_lock
from kg_format_benchmark.pipeline.merge import MergeError, conflict_lines, merge_runs, union_rows
from kg_format_benchmark.pipeline.naming import (
    MAX_NAME_LENGTH,
    conditions_label,
    model_alias,
    run_name,
)
from kg_format_benchmark.pipeline.run_dir import ConfigMismatchError, read_rows, row_key
from kg_format_benchmark.pipeline.runner import SliceMismatchError, open_run, plan_tasks, select_questions
from kg_format_benchmark.pipeline.schedule import Pacer, SessionOptions, Shard, StopRequests, deadline_from, select_models
from kg_format_benchmark.pipeline.status import status_report, status_table

SUBGRAPH = (Triple("Spy Hard", "written by", "Jason Friedberg"), Triple("Spy Hard", "has genre", "Comedy"))
OPEN = OpenQuestion(
    id="bio-1", text="genre of Spy Hard?", q_entities=("Spy Hard",), evidence=SUBGRAPH, answers=("Comedy",), meta={"num_hops": 1}
)
CHOICE = MultipleChoiceQuestion(
    id="hpqa-1",
    text="who wrote Spy Hard?",
    q_entities=("Spy Hard",),
    evidence=SUBGRAPH,
    options={"A": "Leslie Nielsen", "B": "Jason Friedberg"},
    answer="B",
)


class FakeLLM(LLM):
    """Answers correctly when the facts are in the prompt, wrongly without them; can be told to fail."""

    loaded: ClassVar[list[str]] = []
    settings: ClassVar[list[dict]] = []
    asked: ClassVar[list[str]] = []  # the user message of every generation, canary included

    def __init__(
        self,
        name,
        device=None,
        max_new_tokens=48,
        thinking=False,
        dtype="auto",
        thinking_budget=None,
        loop_guard=None,
        fail_on=None,
    ):
        self.name, self.device, self.max_new_tokens, self.revision = name, device or "cpu", max_new_tokens, "abc123"
        self.thinking = thinking
        self.fail_on = fail_on
        FakeLLM.loaded.append(name)
        FakeLLM.settings.append(
            {
                "max_new_tokens": max_new_tokens,
                "thinking": thinking,
                "dtype": dtype,
                "thinking_budget": thinking_budget,
                "loop_guard": loop_guard,
            }
        )

    def generate(self, prompt):
        FakeLLM.asked.append(prompt.user)
        if self.fail_on and self.fail_on in prompt.user:
            raise RuntimeError("out of memory")
        has_facts = "Jason Friedberg" in prompt.user.split("Question:")[0]
        if "Reply with only the letter" in prompt.user:
            text = "B) Jason Friedberg" if has_facts else "A"
        else:
            text = "Comedy" if has_facts else "Drama"
        reasoning = "Let me look at the facts." if self.thinking else None
        return Generation(
            text=text,
            prompt_tokens=len(prompt.user.split()),
            completion_tokens=3,
            seconds=0.01,
            reasoning=reasoning,
            reasoning_tokens=6 if reasoning else None,
        )


@pytest.fixture
def config(tmp_path):
    slices_dir = tmp_path / "slices"
    write_slice(slices_dir / "BioStrat-QA.jsonl", [OPEN])
    write_slice(slices_dir / "HiddenPathQA.jsonl", [CHOICE])
    FakeLLM.loaded = []
    FakeLLM.settings = []
    FakeLLM.asked = []
    return RunConfig.model_validate(
        {
            "name": "test",
            "slices_dir": slices_dir,
            "aliases_dir": tmp_path / "aliases",
            "benchmarks": {"BioStrat-QA": None, "HiddenPathQA": {"questions": ["hpqa-1"]}},
            "models": [
                {"name": "org/Model-A-1B-Instruct", "released": "2026-01-01"},
                {"name": "org/other", "alias": "other", "released": "2026-01-01"},
            ],
            "conditions": ["no_kg", "json"],
            "output": {"dir": tmp_path / "runs"},
        }
    )


def write_yaml(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def as_old_run(run_dir, rows):
    """Turn a run folder into one from before sessions: all rows in a single predictions.jsonl."""
    shutil.rmtree(run_dir.file(RunDirectory.PREDICTIONS_DIR))
    run_dir.file(RunDirectory.PREDICTIONS).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


# --- config ---------------------------------------------------------------------------------------


def test_load_config_with_shorthands(tmp_path):
    path = write_yaml(
        tmp_path, {"name": "x", "benchmarks": {"HiddenPathQA": None}, "models": ["Qwen/Qwen3.5-0.8B"], "conditions": "all"}
    )
    config = load_config(path)
    assert config.conditions == tuple(Condition)
    assert config.models[0].name == "Qwen/Qwen3.5-0.8B"
    assert config.triple_order is TripleOrder.AS_BUILT
    assert config.benchmarks[BenchmarkName.HIDDEN_PATH_QA].limit is None
    assert config.generation.max_new_tokens == 48
    assert config.variants() == [Variant(0, FILL_TO_40, "none")]


def test_variants_are_the_cartesian_product_of_the_subgraph_section(tmp_path):
    subgraph = {"seeds": [0, 1], "noise": ["fill_to_40", "r2.0", "r0"], "ablation": ["none", "drop_answer_hop"]}
    config = load_config(
        write_yaml(
            tmp_path, {"name": "x", "benchmarks": {"HiddenPathQA": None}, "models": ["Qwen/Qwen3.5-0.8B"], "subgraph": subgraph}
        )
    )
    assert config.subgraph.noise == (FILL_TO_40, "r2", "r0")
    assert [variant.id for variant in config.variants()] == [
        f"s{seed}{noise}{ablation}" for seed in (0, 1) for noise in ("", ".n2", ".n0") for ablation in ("", ".a-drop_answer_hop")
    ]


@pytest.mark.parametrize(
    "broken",
    [
        {"benchmarks": {"HiddenPathQA": {"questions": ["q"], "limit": 1}}},  # both ids and limit
        {"benchmarks": {"NoSuchQA": None}},
        {"conditions": ["no_kg", "yaml"]},
        {"conditions": ["json", "json"]},
        {"modles": ["typo"]},  # unknown key
        {"output": {"run_name": "{timestamp}_{colour}"}},
        {"name": "has spaces"},
        {"models": ["org/unknown-model"]},  # release date unknown
        {"models": [{"name": "org/new", "released": "2026-12-01"}]},  # newer than HiddenPathQA
        {"models": ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"]},
        {"models": [{"name": "Qwen/Qwen2.5-1.5B-Instruct", "thinking": True}]},  # no thinking mode
        {"triple_order": "alphabetical"},
        {"subgraph": {"seed": [0]}},  # unknown key
        {"subgraph": {"seeds": []}},
        {"subgraph": {"seeds": [0, 0]}},
        {"subgraph": {"seeds": [-1]}},
        {"subgraph": {"noise": ["r-1"]}},
        {"subgraph": {"noise": ["fill_to_30"]}},
        {"subgraph": {"noise": ["r2", "r2.0"]}},  # the same level twice
        {"subgraph": {"ablation": ["drop_everything"]}},
    ],
)
def test_invalid_configs_are_rejected(tmp_path, broken):
    data = {"name": "x", "benchmarks": {"HiddenPathQA": None}, "models": ["Qwen/Qwen3.5-0.8B"]} | broken
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, data))


def test_with_limit_caps_every_benchmark(config):
    limited = config.with_limit(1)
    assert limited.benchmarks["BioStrat-QA"].limit == 1
    assert limited.benchmarks["HiddenPathQA"].questions == ("hpqa-1",)


# --- naming ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "alias"),
    [
        ("Qwen/Qwen2.5-1.5B-Instruct", "qwen1.5b"),
        ("unsloth/Llama-3.2-1B-Instruct", "llama1b"),
        ("allenai/OLMo-2-0425-1B-Instruct", "olmo1b"),
        ("Qwen/Qwen3.5-4B", "qwen4b"),
        ("google/gemma-4-E4B-it", "gemma4b"),
        ("google/gemma-4-E4B-it-qat-w4a16-ct", "gemma4b-qat"),
        ("org/no-size-here", "no-size-here"),
    ],
)
def test_model_alias(name, alias):
    assert model_alias(ModelSpec(name=name)) == alias


def test_thinking_models_get_their_own_alias_and_key():
    model = ModelSpec(name="Qwen/Qwen3.5-2B", thinking=True)
    assert model_alias(model) == "qwen2b-think"
    assert model.key == "Qwen/Qwen3.5-2B+thinking"
    assert ModelSpec(name="Qwen/Qwen3.5-2B").key == "Qwen/Qwen3.5-2B"


def test_same_model_with_and_without_thinking_is_allowed(tmp_path):
    path = write_yaml(
        tmp_path,
        {
            "name": "x",
            "benchmarks": {"HiddenPathQA": None},
            "models": ["Qwen/Qwen3.5-2B", {"name": "Qwen/Qwen3.5-2B", "thinking": True}],
        },
    )
    config = load_config(path)
    assert [config.max_new_tokens_for(model) for model in config.models] == [48, 48]
    assert [config.thinking_budget_for(model) for model in config.models] == [None, 4096]


def test_configured_alias_wins():
    assert model_alias(ModelSpec(name="Qwen/Qwen2.5-1.5B-Instruct", alias="my qwen")) == "my-qwen"


def test_conditions_label():
    assert conditions_label(tuple(Condition)) == "all"
    assert conditions_label((Condition.NO_KG, Condition.EDGE_LIST)) == "nokg-edgelist"


def test_run_name(config):
    assert run_name(config, datetime(2026, 11, 15, 16, 2), 2, "_limit1") == (
        "2026-11-15_1602_test_bio-hpqa_2q_model1b-other_nokg-json_limit1"
    )


def test_long_run_names_end_with_a_config_hash(config):
    long = config.model_copy(update={"name": "x" * 200})
    name = run_name(long, datetime(2026, 11, 15, 16, 2), 2)
    assert name.startswith("2026-11-15_1602_xxx")
    assert len(name) <= len("2026-11-15_1602") + MAX_NAME_LENGTH


def test_run_folder_names_never_collide(tmp_path):
    first = RunDirectory.create(tmp_path, "run")
    second = RunDirectory.create(tmp_path, "run")
    assert (first.name, second.name) == ("run", "run_2")


# --- running --------------------------------------------------------------------------------------


def test_run_writes_a_complete_run_folder(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)

    predictions = run_dir.read_predictions()
    assert len(predictions) == 2 * 2 * 2  # questions x models x conditions
    assert FakeLLM.loaded == ["org/Model-A-1B-Instruct", "org/other"]  # each model loaded once
    by_condition = {(row["question_id"], row["condition"], row["model"]): row for row in predictions}
    with_facts = by_condition[("hpqa-1", "json", "org/other")]
    assert with_facts["parsed"] == ["B"] and with_facts["hits_at_1"] == 1.0 and with_facts["gold"] == ["B"]
    assert with_facts["model_revision"] == "abc123" and with_facts["subgraph_triples"] == 2
    assert by_condition[("bio-1", "no_kg", "org/other")]["hits_at_1"] == 0.0
    assert by_condition[("bio-1", "json", "org/other")]["meta"] == {"num_hops": 1}
    closed_book = by_condition[("bio-1", "no_kg", "org/other")]  # the subgraph fields describe the variant anyway
    assert {key: closed_book[key] for key in ("variant", "subgraph_seed", "noise", "ablation")} == {
        "variant": "s0",
        "subgraph_seed": 0,
        "noise": FILL_TO_40,
        "ablation": "none",
    }
    assert (closed_book["evidence_triples"], closed_book["distractor_triples"], closed_book["answer_in_context"]) == (2, 0, True)
    assert len(closed_book["subgraph_sha256"]) == 64

    prompts = [json.loads(line) for line in run_dir.file(RunDirectory.PROMPTS).read_text().splitlines()]
    assert len(prompts) == 2 * 2  # questions x conditions, independent of the model

    manifest = run_dir.read_manifest()
    assert manifest["status"] == "finished"
    assert set(manifest["models"]) == {"org/Model-A-1B-Instruct", "org/other"}
    assert manifest["slices"]["HiddenPathQA"]["questions"] == ["hpqa-1"]
    assert manifest["generation"]["chat_template_date"]
    assert manifest["generation"]["loop_guard"] == {"enabled": True, "min_repeats": 3, "max_period": 256, "min_span": 24}
    assert manifest["subgraph"] == {"seeds": [0], "noise": [FILL_TO_40], "ablation": ["none"]}

    for name in (RunDirectory.CONFIG, RunDirectory.SUMMARY_CSV, RunDirectory.SUMMARY_MARKDOWN):
        assert run_dir.file(name).exists(), name
    assert len(list(run_dir.file(RunDirectory.LOGS_DIR).glob("*.log"))) == 1
    assert "## HiddenPathQA, variant s0: Hits@1" in run_dir.file(RunDirectory.SUMMARY_MARKDOWN).read_text()


def test_every_variant_is_asked_and_summarized_separately(config):
    subgraph = SubgraphSettings(seeds=(0, 1), ablation=(Ablation.NONE, Ablation.DROP_ANSWER_HOP))
    run_dir = start_run(config.model_copy(update={"subgraph": subgraph}))
    run(run_dir, llm_factory=FakeLLM)

    predictions = run_dir.read_predictions()
    assert len(predictions) == 2 * 4 * 2 * 2  # questions x variants x models x conditions
    assert len(run_dir.file(RunDirectory.PROMPTS).read_text().splitlines()) == 2 * 4 * 2
    assert FakeLLM.loaded == ["org/Model-A-1B-Instruct", "org/other"]
    by_key = {(row["question_id"], row["variant"], row["condition"], row["model"]): row for row in predictions}
    ablated = by_key[("hpqa-1", "s1.a-drop_answer_hop", "json", "org/other")]  # the answer's triple is gone
    assert (ablated["evidence_triples"], ablated["answer_in_context"], ablated["hits_at_1"]) == (1, False, 0.0)
    assert by_key[("hpqa-1", "s1", "json", "org/other")]["hits_at_1"] == 1.0
    table = summarize(run_dir)
    assert len(table) == 2 * 4 * 2 * 2
    assert set(table["variant"]) == {"s0", "s1", "s0.a-drop_answer_hop", "s1.a-drop_answer_hop"}


def test_summary_aggregates_per_benchmark_model_condition(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    table = summarize(run_dir)
    assert len(table) == 2 * 2 * 2
    json_rows = table[table["condition"] == "json"]
    assert (json_rows["hits_at_1"] == 1.0).all()
    assert (table["errors"] == 0).all()
    assert (table["parse_failure_rate"] == 0).all()


def test_errors_are_recorded_and_retried_on_resume(config):
    run_dir = start_run(config)

    def failing_factory(name, **settings):
        return FakeLLM(name, fail_on="genre of Spy Hard", **settings)

    run(run_dir, llm_factory=failing_factory)
    failed = [row for row in run_dir.read_predictions() if row["error"]]
    assert len(failed) == 2 * 2  # the open question, both models, both conditions
    assert failed[0]["hits_at_1"] is None
    assert summarize(run_dir)["errors"].sum() == 4

    FakeLLM.loaded = []
    run(run_dir, llm_factory=FakeLLM)  # resume: only the failed generations run again
    assert len(run_dir.read_predictions()) == 8 + 4
    assert summarize(run_dir)["errors"].sum() == 0
    assert len(run_dir.read_manifest()["sessions"]) == 2


def test_resume_of_a_finished_run_loads_no_model(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    FakeLLM.loaded = []
    run(run_dir, llm_factory=FakeLLM)
    assert FakeLLM.loaded == []


def test_unknown_question_id_fails_before_any_model_loads(config):
    broken = config.model_copy(
        update={"benchmarks": {"HiddenPathQA": config.benchmarks["HiddenPathQA"].model_copy(update={"questions": ("missing",)})}}
    )
    with pytest.raises(ValueError, match="unknown question ids"):
        start_run(broken)


def with_templates(config, tmp_path, templates):
    """The test config with the `natural_language` condition and `templates` as both benchmarks' template file."""
    verbalization_dir = tmp_path / "verbalization"
    verbalization_dir.mkdir()
    for benchmark in config.benchmarks:
        (verbalization_dir / f"{benchmark}.yaml").write_text(yaml.safe_dump(templates), encoding="utf-8")
    return config.model_copy(update={"conditions": (Condition.NATURAL_LANGUAGE,), "verbalization_dir": verbalization_dir})


def test_natural_language_prompts_use_the_benchmark_templates(config, tmp_path):
    templated = with_templates(
        config,
        tmp_path,
        {"written by": {"template": "{head} was written by {tail}."}, "has genre": {"template": "{head} has the genre {tail}."}},
    )
    run_dir = start_run(templated)
    run(run_dir, llm_factory=FakeLLM)
    prompts = [json.loads(line) for line in run_dir.file(RunDirectory.PROMPTS).read_text().splitlines()]
    assert len(prompts) == 2
    sentences = ("Spy Hard was written by Jason Friedberg.", "Spy Hard has the genre Comedy.")
    assert all(sentence in prompt["user"] for prompt in prompts for sentence in sentences)
    assert {row["condition"] for row in run_dir.read_predictions()} == {"natural_language"}


def test_a_missing_template_fails_the_run_before_anything_is_created(config, tmp_path, capsys):
    templated = with_templates(config, tmp_path, {"written by": {"template": "{head} was written by {tail}."}})
    with pytest.raises(MissingTemplateError, match="BioStrat-QA: missing relation 'has genre'"):
        start_run(templated)
    with pytest.raises(MissingTemplateError, match="HiddenPathQA: missing relation 'has genre'"):
        open_run(templated, tmp_path / "campaign")
    assert not (tmp_path / "runs").exists() and not (tmp_path / "campaign").exists()
    path = write_yaml(tmp_path, yaml.safe_load(dump_config(templated)))
    with pytest.raises(SystemExit, match="kgfb run: error: natural_language cannot render every triple"):
        main(["run", str(path)])
    assert FakeLLM.loaded == []


def test_a_missing_template_file_fails_the_run(config, tmp_path):
    templated = config.model_copy(update={"conditions": (Condition.NATURAL_LANGUAGE,), "verbalization_dir": tmp_path / "none"})
    with pytest.raises(MissingTemplateError, match=r"BioStrat-QA\.yaml not found"):
        start_run(templated)
    assert start_run(config.model_copy(update={"verbalization_dir": tmp_path / "none"}))  # no natural_language: not needed


def test_describe_question(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    text = describe_question(run_dir, "hpqa-1", with_prompts=True)
    assert "gold: B" in text
    assert "--- prompt: s0 json ---" in text
    assert "parsed=['B']" in text


def test_answer_aliases_are_scored_separately(config):
    write_aliases(config.aliases_dir / "BioStrat-QA.json", {"Comedy": AliasEntry("Q1", ("Drama",))})
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    rows = {(row["question_id"], row["condition"], row["model"]): row for row in run_dir.read_predictions()}
    closed_book = rows[("bio-1", "no_kg", "org/other")]  # replies "Drama"
    assert (closed_book["hits_at_1"], closed_book["hits_at_1_alias"]) == (0.0, 1.0)
    assert closed_book["gold_aliases"] == {"Comedy": ["Drama"]}
    assert run_dir.read_manifest()["slices"]["BioStrat-QA"]["aliases"]["sha256"]
    assert "Hits@1 with answer aliases" in run_dir.file(RunDirectory.SUMMARY_MARKDOWN).read_text()


def test_thinking_model_records_reasoning_and_gets_the_thinking_budget(config):
    thinking = config.model_copy(update={"models": (ModelSpec(name="Qwen/Qwen3.5-2B", thinking=True),)})
    run_dir = start_run(thinking)
    run(run_dir, llm_factory=FakeLLM)
    assert FakeLLM.settings[0]["thinking"] is True
    assert FakeLLM.settings[0]["max_new_tokens"] == thinking.generation.max_new_tokens
    assert FakeLLM.settings[0]["thinking_budget"] == thinking.generation.thinking_max_new_tokens
    assert FakeLLM.settings[0]["loop_guard"] == LoopGuard(min_repeats=3, max_period=256, min_span=24)
    row = run_dir.read_predictions()[0]
    assert row["model"] == "Qwen/Qwen3.5-2B+thinking" and row["model_name"] == "Qwen/Qwen3.5-2B"
    assert row["reasoning"] == "Let me look at the facts." and row["reasoning_tokens"] == 6
    assert set(run_dir.read_manifest()["models"]) == {"Qwen/Qwen3.5-2B+thinking"}


def test_old_run_folders_with_removed_fields_still_summarize_and_show(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    saved = yaml.safe_load(run_dir.file(RunDirectory.CONFIG).read_text(encoding="utf-8"))
    run_dir.file(RunDirectory.CONFIG).write_text(yaml.safe_dump(saved | {"kge_dir": "data/kge"}), encoding="utf-8")
    rows = run_dir.read_predictions()
    as_old_run(run_dir, [row | {"soft_tokens": 0} for row in rows])
    assert run_dir.read_config() == config
    assert len(summarize(run_dir)) == 2 * 2 * 2
    assert "parsed=['B']" in describe_question(run_dir, "hpqa-1")
    assert len(run_dir.completed_keys()) == len(rows)


def test_rows_from_before_subgraph_variants_summarize_show_and_resume(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    variant_fields = {"variant", "subgraph_seed", "noise", "ablation", "evidence_triples", "distractor_triples"}
    variant_fields |= {"subgraph_sha256", "answer_in_context"}
    rows = [{key: value for key, value in row.items() if key not in variant_fields} for row in run_dir.read_predictions()]
    as_old_run(run_dir, rows)
    prompts = [json.loads(line) for line in run_dir.file(RunDirectory.PROMPTS).read_text().splitlines()]
    run_dir.file(RunDirectory.PROMPTS).write_text(
        "".join(json.dumps({key: value for key, value in prompt.items() if key != "variant"}) + "\n" for prompt in prompts),
        encoding="utf-8",
    )

    assert set(summarize(run_dir)["variant"]) == {LEGACY_VARIANT_ID}
    text = describe_question(run_dir, "hpqa-1", with_prompts=True)
    assert f"--- prompt: {LEGACY_VARIANT_ID} json ---" in text and "parsed=['B']" in text
    assert {key[2] for key in run_dir.completed_keys()} == {LEGACY_VARIANT_ID}

    FakeLLM.loaded = []
    run(run_dir, llm_factory=FakeLLM)  # an old subgraph is not variant s0: resume asks s0 anew
    assert FakeLLM.loaded == ["org/Model-A-1B-Instruct", "org/other"]
    assert set(summarize(run_dir)["variant"]) == {LEGACY_VARIANT_ID, "s0"}


def test_a_typo_in_a_saved_section_is_still_rejected(config):
    run_dir = start_run(config)
    saved = yaml.safe_load(run_dir.file(RunDirectory.CONFIG).read_text(encoding="utf-8"))
    saved["generation"]["max_new_tokns"] = 5
    run_dir.file(RunDirectory.CONFIG).write_text(yaml.safe_dump(saved), encoding="utf-8")
    with pytest.raises(ValidationError):
        run_dir.read_config()


def test_a_top_level_typo_in_a_saved_config_is_rejected(config):
    run_dir = start_run(config)
    saved = yaml.safe_load(run_dir.file(RunDirectory.CONFIG).read_text(encoding="utf-8"))
    run_dir.file(RunDirectory.CONFIG).write_text(yaml.safe_dump(saved | {"triple_oder": "as_built"}), encoding="utf-8")
    with pytest.raises(ValidationError):
        run_dir.read_config()


def test_resumed_pre_alias_rows_get_the_strict_score_as_alias_score(config):
    run_dir = start_run(config)
    run(run_dir, llm_factory=FakeLLM)
    rows = run_dir.read_predictions()
    older = [{key: value for key, value in row.items() if not key.endswith("_alias")} for row in rows[:2]]
    as_old_run(run_dir, older + rows[2:])
    table = summarize(run_dir)
    assert table["hits_at_1_alias"].notna().all()
    assert "alias=nan" not in describe_question(run_dir, older[0]["question_id"])


# --- sessions: night runs on several stations (T03) ------------------------------------------------

MODEL_A, MODEL_B = "org/Model-A-1B-Instruct", "org/other"
VOLATILE_FIELDS = {"run", "station", "session", "seconds"}  # name the folder or session, or measure time


class FakeClock:
    """A local clock that moves one minute on at every reading, so a session's pace is known without sleeping."""

    def __init__(self, start=None):
        """Start at 20:00 local time unless told otherwise."""
        self.now = start or datetime(2026, 12, 22, 20, 0).astimezone()

    def __call__(self):
        """The next minute."""
        self.now += timedelta(minutes=1)
        return self.now


class DriftingLLM(FakeLLM):
    """The fake model as another station might run it: closed-book open questions get another wrong reply."""

    def generate(self, prompt):
        """Reply 'Horror' where the fake model replies 'Drama'."""
        generation = super().generate(prompt)
        return replace(generation, text="Horror") if generation.text == "Drama" else generation


class SignallingLLM(FakeLLM):
    """Sends its own process SIGTERM during every generation with thinking on (the canary runs without)."""

    def generate(self, prompt):
        """Generate, and ask the session to stop if thinking is on."""
        generation = super().generate(prompt)
        if self.thinking:
            os.kill(os.getpid(), signal.SIGTERM)
        return generation


class OutOfMemoryLLM(FakeLLM):
    """Runs out of GPU memory on generations with thinking on, as long as `out_of_memory` is above zero."""

    out_of_memory: ClassVar[int] = 0

    def generate(self, prompt):
        """Raise `torch.OutOfMemoryError` (and count it down) or generate."""
        if self.thinking and OutOfMemoryLLM.out_of_memory > 0:
            OutOfMemoryLLM.out_of_memory -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        return super().generate(prompt)


def session(station="station-a", clock=None, **options):
    """Session options for a test: a fixed station name and a fake clock."""
    return SessionOptions(station=station, clock=clock or FakeClock(), **options)


def stable_rows(run_dir):
    """One row per work unit (the union of every session), without the fields that differ between equal runs."""
    rows = union_rows(run_dir.read_predictions()).rows
    return [{key: value for key, value in row.items() if key not in VOLATILE_FIELDS} for row in rows]


def with_questions(config, count):
    """The test config with `count` open BioStrat-QA questions instead of one."""
    write_slice(config.slices_dir / "BioStrat-QA.jsonl", [replace(OPEN, id=f"bio-{number}") for number in range(1, count + 1)])
    return config


def all_keys(config):
    """Every work-unit key of a config."""
    return {task.key(model) for task in plan_tasks(select_questions(config), config) for model in config.models}


def run_shard_in_process(path, shard, station, barrier):
    """In a child process: wait until every child is ready, then run one shard of the run folder with the fake LLM."""
    barrier.wait(timeout=60)
    run(RunDirectory(path), llm_factory=FakeLLM, options=SessionOptions(shard=Shard.parse(shard), station=station))


def test_run_dir_is_started_once_resumed_later_and_refuses_another_config(config, tmp_path):
    path = tmp_path / "campaign"
    assert open_run(config, path).path == path
    saved = path.joinpath(RunDirectory.CONFIG).read_text()
    assert open_run(config, path).path == path
    assert path.joinpath(RunDirectory.CONFIG).read_text() == saved
    with pytest.raises(ConfigMismatchError, match="use another --run-dir"):
        open_run(config.model_copy(update={"name": "other"}), path)


def test_pause_at_the_deadline_and_resume_give_the_same_predictions_as_one_run(config, tmp_path):
    seeds = config.model_copy(update={"subgraph": SubgraphSettings(seeds=(0, 1))})
    whole = open_run(seeds, tmp_path / "whole")
    assert run(whole, llm_factory=FakeLLM, options=session()) == "finished"

    nights = open_run(seeds, tmp_path / "nights")
    clock = FakeClock()
    deadline = clock.now + timedelta(minutes=8)
    assert run(nights, llm_factory=FakeLLM, options=session(clock=clock, deadline=deadline)) == "paused"
    first_night = nights.read_predictions()
    assert 0 < len(first_night) < len(all_keys(seeds))
    assert run(nights, llm_factory=FakeLLM, options=session()) == "finished"

    assert stable_rows(nights) == stable_rows(whole)
    assert [row_key(row) for row in nights.read_predictions()[: len(first_night)]] == [row_key(row) for row in first_night]
    paused, finished = nights.read_sessions()
    assert (paused["status"], finished["status"]) == ("paused", "finished")
    assert paused["reason"].startswith("deadline") and paused["units_done"] == len(first_night)
    assert nights.read_manifest()["status"] == "finished"
    assert len(nights.prediction_files()) == 2


class BatchingLLM(FakeLLM):
    """The fake model behind a batching backend: answers a window of prompts in one call and records each call's size."""

    windows: ClassVar[list[int]] = []

    def __init__(self, name, batch_size=1, **settings):
        """Load the fake model and remember the batch size, as a batching backend does."""
        super().__init__(name, **settings)
        self.batch_size = batch_size

    def generate_batch(self, prompts):
        """Answer every prompt of the window, recording how many there were."""
        BatchingLLM.windows.append(len(prompts))
        return [self.generate(prompt) for prompt in prompts]


def test_a_batching_backend_gets_windows_and_writes_the_same_predictions_in_work_order(config, tmp_path):
    seeds = with_questions(config, 3).model_copy(update={"subgraph": SubgraphSettings(seeds=(0, 1))})
    single = open_run(seeds, tmp_path / "single")
    assert run(single, llm_factory=FakeLLM, options=session()) == "finished"

    generation = seeds.generation.model_copy(update={"backend": "hf_batched", "batch_size": 2})
    batched = open_run(seeds.model_copy(update={"generation": generation}), tmp_path / "batched")
    BatchingLLM.windows = []
    assert run(batched, llm_factory=BatchingLLM, options=session()) == "finished"

    assert [row_key(row) for row in batched.read_predictions()] == [row_key(row) for row in single.read_predictions()]
    assert stable_rows(batched) == stable_rows(single)
    generated = [row for row in batched.read_predictions() if row["reused_from"] is None]
    assert sum(BatchingLLM.windows) == len(generated) and 1 < max(BatchingLLM.windows) <= 2 * 4
    assert len(generated) < len(batched.read_predictions())  # no_kg of seed 1 reuses seed 0's reply


def test_a_deadline_before_the_first_unit_loads_no_model(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    clock = FakeClock()
    assert run(run_dir, llm_factory=FakeLLM, options=session(clock=clock, deadline=clock.now)) == "paused"
    assert FakeLLM.loaded == [] and run_dir.read_predictions() == []


def test_kgfb_run_pauses_at_the_deadline_with_exit_code_zero(config, tmp_path, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(dump_config(config), encoding="utf-8")
    main(["run", str(path), "--run-dir", str(tmp_path / "campaign"), "--max-hours", "0"])
    assert "session paused" in capsys.readouterr().out
    assert RunDirectory(tmp_path / "campaign").read_sessions()[0]["reason"].startswith("deadline")


def test_a_stop_signal_finishes_the_unit_then_pauses(config, tmp_path):
    thinking = config.model_copy(update={"models": (ModelSpec(name="Qwen/Qwen3.5-2B", thinking=True),)})
    run_dir = open_run(thinking, tmp_path / "run")
    original = signal.getsignal(signal.SIGTERM)
    assert run(run_dir, llm_factory=SignallingLLM, options=session()) == "paused"
    assert len(run_dir.read_predictions()) == 1
    assert run_dir.read_sessions()[0]["reason"] == "signal SIGTERM"
    assert signal.getsignal(signal.SIGTERM) == original


def test_a_second_stop_signal_aborts():
    with StopRequests() as stop:
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.signal_name == "SIGTERM"
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)


def test_the_deadline_is_the_next_until_or_max_hours_whichever_comes_first():
    evening = datetime(2026, 12, 22, 20, 0).astimezone()
    assert deadline_from("07:30", None, evening) == datetime(2026, 12, 23, 7, 30).astimezone()
    assert deadline_from("21:00", None, evening) == datetime(2026, 12, 22, 21, 0).astimezone()
    assert deadline_from("07:30", 2, evening) == evening + timedelta(hours=2)
    assert deadline_from(None, None, evening) is None


def test_a_unit_starts_only_if_one_and_a_half_mean_units_fit_before_the_deadline():
    start = datetime(2026, 12, 22, 7, 0).astimezone()
    pacer = Pacer(start + timedelta(seconds=100), lambda: start, seconds=[60.0])
    assert pacer.has_time()  # 1.5 x 60 s = 90 s
    pacer.record(80.0)
    assert not pacer.has_time()  # 1.5 x 70 s = 105 s
    assert Pacer(None, lambda: start).has_time()


def test_models_option_runs_only_the_named_models(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session(models=("other",)))
    assert FakeLLM.loaded == [MODEL_B]
    assert {row["model"] for row in run_dir.read_predictions()} == {MODEL_B}
    assert [model.key for model in select_models(config, [MODEL_B, "model1b"])] == [MODEL_A, MODEL_B]
    with pytest.raises(ValueError, match="unknown models"):
        select_models(config, ["qwen9b"])


def test_shards_are_disjoint_and_together_cover_every_question():
    question_ids = [f"q{number}" for number in range(300)]
    shards = [Shard(index, 3) for index in (1, 2, 3)]
    for question_id in question_ids:
        assert sum(shard.contains("BioStrat-QA", question_id) for shard in shards) == 1
    assert all(any(shard.contains("BioStrat-QA", question_id) for question_id in question_ids) for shard in shards)
    assert Shard.parse("2/3") == Shard(2, 3)
    for text in ("0/2", "3/2", "a/b", "2"):
        with pytest.raises(ValueError):
            Shard.parse(text)


def test_shard_runs_together_give_the_whole_run(config, tmp_path):
    many = with_questions(config, 8)
    run_dir = open_run(many, tmp_path / "run")
    for index in (1, 2):
        assert run(run_dir, llm_factory=FakeLLM, options=session(shard=Shard(index, 2))) == "finished"
    first, second = (read_rows(path) for path in run_dir.prediction_files())
    assert first and second
    assert {(row["benchmark"], row["question_id"]) for row in first}.isdisjoint(
        (row["benchmark"], row["question_id"]) for row in second
    )
    assert {row_key(row) for row in run_dir.read_predictions()} == all_keys(many)
    assert run_dir.read_manifest()["status"] == "finished"


def test_two_processes_write_one_run_folder_at_the_same_time(config, tmp_path):
    many = with_questions(config, 8)
    run_dir = open_run(many, tmp_path / "shared")
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    processes = [
        context.Process(target=run_shard_in_process, args=(run_dir.path, f"{index}/2", f"station-{index}", barrier))
        for index in (1, 2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
    assert [process.exitcode for process in processes] == [0, 0]

    union = union_rows(run_dir.read_predictions())
    assert {row_key(row) for row in union.rows} == all_keys(many) and union.duplicates == 0
    assert len(run_dir.prediction_files()) == 2
    for path in run_dir.prediction_files():
        rows = read_rows(path)
        shard = Shard(int(rows[0]["station"].removeprefix("station-")), 2)
        assert all(shard.contains(row["benchmark"], row["question_id"]) for row in rows)
    assert [session["status"] for session in run_dir.read_sessions()] == ["finished", "finished"]
    assert not list(run_dir.file(RunDirectory.LOCKS_DIR).glob("*.lock"))


def test_a_lock_is_exclusive_until_its_heartbeat_is_stale(tmp_path):
    now = [1000.0]
    path = tmp_path / "locks" / "model.lock"
    first = ModelLock(path, "station-a", "s1", clock=lambda: now[0], heartbeat_seconds=3600)
    second = ModelLock(path, "station-b", "s2", clock=lambda: now[0], heartbeat_seconds=3600)
    assert first.acquire() is None
    holder = second.acquire()
    assert holder is not None and holder["station"] == "station-a"

    now[0] += STALE_SECONDS + 1
    assert second.acquire() is None
    lock = read_lock(path)
    assert lock is not None and (lock["station"], lock["heartbeat"]) == ("station-b", now[0])
    first.beat()
    assert first.lost
    first.release()
    assert path.exists()  # not first's lock any more
    second.release()
    assert not path.exists()


def test_a_late_heartbeat_after_a_takeover_keeps_the_new_owner(tmp_path):
    now = [1000.0]
    path = tmp_path / "locks" / "model.lock"
    first = ModelLock(path, "station-a", "s1", clock=lambda: now[0], heartbeat_seconds=3600)
    second = ModelLock(path, "station-b", "s2", clock=lambda: now[0], heartbeat_seconds=3600)
    assert first.acquire() is None
    now[0] += STALE_SECONDS + 1
    assert second.acquire() is None
    first.beat()
    assert first.lost and second.holds()
    second.release()


@pytest.mark.parametrize(
    ("held", "wanted", "blocked"),
    [(None, Shard(1, 2), True), (Shard(1, 2), None, True), (Shard(1, 2), Shard(1, 3), True), (Shard(1, 2), Shard(2, 2), False)],
)
def test_a_lock_blocks_overlapping_shards_of_the_same_model(tmp_path, held, wanted, blocked):
    folder = tmp_path / "locks"
    first = ModelLock(folder / lock_file_name(MODEL_A, held), "station-a", "s1", heartbeat_seconds=3600)
    second = ModelLock(folder / lock_file_name(MODEL_A, wanted), "station-b", "s2", heartbeat_seconds=3600)
    other_model = ModelLock(folder / lock_file_name(MODEL_B, wanted), "station-c", "s3", heartbeat_seconds=3600)
    assert first.acquire() is None
    assert (second.acquire() is not None) is blocked
    assert not second.path.exists() or not blocked
    assert other_model.acquire() is None
    for lock in (first, second, other_model):
        lock.release()


def test_a_model_locked_by_a_live_session_is_skipped_and_a_stale_lock_is_taken_over(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    lock = run_dir.file(RunDirectory.LOCKS_DIR) / lock_file_name(MODEL_B)
    lock.parent.mkdir()
    holder = {"station": "station-b", "pid": 1, "session": "elsewhere"}
    lock.write_text(json.dumps(holder | {"heartbeat": time.time()}), encoding="utf-8")
    assert run(run_dir, llm_factory=FakeLLM, options=session()) == "locked"
    assert FakeLLM.loaded == [MODEL_A]
    assert run_dir.read_sessions()[-1]["reason"] == f"held by another session: {MODEL_B}"
    assert "station-b pid 1, heartbeat" in status_report(run_dir)

    stale = time.time() - STALE_SECONDS - 1
    os.utime(lock, (stale, stale))
    assert run(run_dir, llm_factory=FakeLLM, options=session()) == "finished"
    assert FakeLLM.loaded == [MODEL_A, MODEL_B] and not lock.exists()
    assert {row_key(row) for row in run_dir.read_predictions()} == all_keys(config)


def test_a_truncated_last_line_is_dropped_logged_and_done_again(config, tmp_path, caplog):
    run_dir = open_run(config, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())
    [path] = run_dir.prediction_files()
    complete = path.read_bytes()
    path.write_bytes(complete[: complete.rstrip(b"\n").rfind(b"\n") + 1] + complete.splitlines()[-1][:40])

    assert len(run_dir.read_predictions()) == 7
    assert "dropped a truncated last line" in caplog.text
    run(run_dir, llm_factory=FakeLLM, options=session())
    assert len(read_rows(run_dir.prediction_files()[1])) == 1
    assert {row_key(row) for row in run_dir.read_predictions()} == all_keys(config)


def test_a_broken_line_in_the_middle_of_a_file_is_an_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"unit": 1}\n{"unit": \n{"unit": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":2: broken line"):
        read_rows(path)


def test_identical_prompts_are_generated_once_per_model(config, tmp_path):
    seeds = config.model_copy(update={"subgraph": SubgraphSettings(seeds=(0, 1, 2))})
    run_dir = open_run(seeds, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())

    rows = run_dir.read_predictions()
    assert len(rows) == len(all_keys(seeds)) == 2 * 3 * 2 * 2
    by_key = {row_key(row): row for row in rows}
    closed_book = [row for row in rows if row["condition"] == "no_kg" and row["variant"] != "s0"]
    for row in closed_book:
        source = (row["benchmark"], row["question_id"], "s0", row["model"], "no_kg")
        assert tuple(row["reused_from"]) == source and row["reply"] == by_key[source]["reply"]
    lines = run_dir.file(RunDirectory.PROMPTS).read_text(encoding="utf-8").splitlines()
    prompts = {(prompt["system"], prompt["user"]) for prompt in map(json.loads, lines)}
    generated = [row for row in rows if row["reused_from"] is None]
    assert len(generated) == 2 * len(prompts)
    canary_prompts = 2 * min(8, len(prompts))
    assert len(FakeLLM.asked) == len(generated) + canary_prompts
    assert sum(session["units_reused"] for session in run_dir.read_sessions()) == len(rows) - len(generated)


def test_the_canary_of_a_later_session_reports_drift(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    clock = FakeClock()
    run(run_dir, llm_factory=FakeLLM, options=session(clock=clock, deadline=clock.now + timedelta(minutes=8)))
    reference = read_rows(run_dir.file(RunDirectory.CANARY_DIR) / canary_file_name(MODEL_A))
    assert len(reference) == 2 * 2  # every distinct prompt of the run, as it has fewer than 8

    run(run_dir, llm_factory=DriftingLLM, options=session(station="station-b"))
    first, second = run_dir.read_sessions()
    assert first["canary"][MODEL_A]["mismatches"] == []
    canary = second["canary"][MODEL_A]
    assert canary["reference"] == f"station-a/{first['session']}" and canary["checked"] == 4
    assert [(mismatch["expected"], mismatch["got"]) for mismatch in canary["mismatches"]] == [("Drama", "Horror")]
    assert second["canary"][MODEL_B] == {"reference": f"station-b/{second['session']}", "checked": 4, "mismatches": []}


def test_out_of_memory_is_retried_once_then_recorded(config, tmp_path):
    thinking = config.model_copy(update={"models": (ModelSpec(name="Qwen/Qwen3.5-2B", thinking=True),)})
    OutOfMemoryLLM.out_of_memory = 1
    once = open_run(thinking, tmp_path / "once")
    run(once, llm_factory=OutOfMemoryLLM, options=session())
    assert all(row["error"] is None for row in once.read_predictions())

    OutOfMemoryLLM.out_of_memory = 2
    twice = open_run(thinking, tmp_path / "twice")
    run(twice, llm_factory=OutOfMemoryLLM, options=session())
    errors = [row["error"] for row in twice.read_predictions()]
    assert "OutOfMemoryError" in errors[0] and errors[1:] == [None, None, None]


def test_a_resume_refuses_slice_files_that_changed(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())
    write_slice(config.slices_dir / "BioStrat-QA.jsonl", [replace(OPEN, text="genre of the film Spy Hard?")])
    with pytest.raises(SliceMismatchError, match="BioStrat-QA"):
        run(run_dir, llm_factory=FakeLLM, options=session())
    assert run_dir.read_sessions()[-1]["status"] == "failed"


def test_a_resume_refuses_alias_files_that_changed(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())
    write_aliases(config.aliases_dir / "BioStrat-QA.json", {"Comedy": AliasEntry("Q1", ("Drama",))})
    with pytest.raises(SliceMismatchError, match="BioStrat-QA"):
        run(run_dir, llm_factory=FakeLLM, options=session())


TEMPLATES = {
    "written by": {"template": "{head} was written by {tail}."},
    "has genre": {"template": "{head} has the genre {tail}."},
}


def change_templates(config):
    """Reword one template of BioStrat-QA; the file stays valid."""
    changed = TEMPLATES | {"has genre": {"template": "The genre of {head} is {tail}."}}
    (config.verbalization_dir / "BioStrat-QA.yaml").write_text(yaml.safe_dump(changed), encoding="utf-8")


def test_a_resume_refuses_templates_that_changed(config, tmp_path):
    templated = with_templates(config, tmp_path, TEMPLATES)
    run_dir = open_run(templated, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())
    prompts = run_dir.file(RunDirectory.PROMPTS).read_text()
    change_templates(templated)
    with pytest.raises(SliceMismatchError, match="BioStrat-QA"):
        run(run_dir, llm_factory=FakeLLM, options=session())
    assert run_dir.file(RunDirectory.PROMPTS).read_text() == prompts


def test_templates_do_not_matter_to_a_run_without_natural_language(config, tmp_path):
    templated = with_templates(config, tmp_path, TEMPLATES).model_copy(update={"conditions": (Condition.JSON,)})
    run_dir = open_run(templated, tmp_path / "run")
    run(run_dir, llm_factory=FakeLLM, options=session())
    change_templates(templated)
    assert run(run_dir, llm_factory=FakeLLM, options=session()) == "finished"


def test_merge_refuses_run_folders_made_with_other_templates(config, tmp_path):
    templated = with_templates(config, tmp_path, TEMPLATES)
    here = open_run(templated, tmp_path / "here")
    run(here, llm_factory=FakeLLM, options=session())
    change_templates(templated)
    there = open_run(templated, tmp_path / "there")
    run(there, llm_factory=FakeLLM, options=session(station="station-b"))
    with pytest.raises(MergeError, match="template"):
        merge_runs(tmp_path / "merged", [here.path, there.path])


def test_status_counts_units_per_model_and_benchmark(config, tmp_path):
    run_dir = open_run(config, tmp_path / "run")
    clock = FakeClock()
    run(run_dir, llm_factory=FakeLLM, options=session(clock=clock, deadline=clock.now + timedelta(minutes=8)))
    table = status_table(run_dir)
    assert table[["model", "benchmark", "done", "total"]].values.tolist() == [
        [MODEL_A, "BioStrat-QA", 1, 2],
        [MODEL_A, "HiddenPathQA", 0, 2],
        [MODEL_B, "BioStrat-QA", 0, 2],
        [MODEL_B, "HiddenPathQA", 0, 2],
    ]
    report = status_report(run_dir)
    assert "1/8 units done" in report and "station station-a: paused" in report


def test_duplicates_with_different_replies_are_reported(config, tmp_path):
    here = open_run(config, tmp_path / "here")
    run(here, llm_factory=FakeLLM, options=session())
    there = open_run(config, tmp_path / "there")
    run(there, llm_factory=DriftingLLM, options=session(station="station-b"))

    union = union_rows([*here.read_predictions(), *there.read_predictions()])
    assert len(union.rows) == 8 and union.duplicates == 8
    assert [row["station"] for row in union.rows] == ["station-a"] * 8  # the first successful row of each unit
    assert {conflict.key for conflict in union.conflicts} == {
        ("BioStrat-QA", "bio-1", "s0", model, "no_kg") for model in (MODEL_A, MODEL_B)
    }
    lines = conflict_lines(union)
    assert lines[0] == "8 duplicate generations, 2 with different replies"
    assert any("station-b/" in line and "'Horror'" in line for line in lines)


def test_merge_unites_copied_run_folders_and_refuses_other_configs(config, tmp_path):
    here = open_run(config, tmp_path / "here")
    run(here, llm_factory=FakeLLM, options=session())
    there = open_run(config, tmp_path / "there")
    run(there, llm_factory=DriftingLLM, options=session(station="station-b"))

    union = merge_runs(tmp_path / "merged", [here.path, there.path])
    assert (len(union.rows), union.duplicates, len(union.conflicts)) == (8, 8, 2)
    merged = RunDirectory(tmp_path / "merged")
    assert len(merged.prediction_files()) == 2 and len(merged.read_sessions()) == 2
    assert merge_runs(tmp_path / "merged", [here.path]).duplicates == 8  # merging again adds nothing

    other = open_run(config.model_copy(update={"name": "other"}), tmp_path / "other")
    with pytest.raises(MergeError, match="different configs"):
        merge_runs(tmp_path / "merged-other", [here.path, other.path])


def test_merge_refuses_run_folders_scored_with_other_alias_files(config, tmp_path):
    here = open_run(config, tmp_path / "here")
    run(here, llm_factory=FakeLLM, options=session())
    write_aliases(config.aliases_dir / "BioStrat-QA.json", {"Comedy": AliasEntry("Q1", ("Drama",))})
    there = open_run(config, tmp_path / "there")
    run(there, llm_factory=FakeLLM, options=session(station="station-b"))
    with pytest.raises(MergeError, match="alias"):
        merge_runs(tmp_path / "merged", [here.path, there.path])
