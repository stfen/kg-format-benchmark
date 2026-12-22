import json
import shutil
from datetime import datetime
from typing import ClassVar

import pytest
import yaml
from pydantic import ValidationError

from kg_format_benchmark.aliases import AliasEntry, write_aliases
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import write_slice
from kg_format_benchmark.llm import LLM, Generation
from kg_format_benchmark.llm.loops import LoopGuard
from kg_format_benchmark.models.conditions import Condition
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
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig, SubgraphSettings
from kg_format_benchmark.pipeline.naming import (
    MAX_NAME_LENGTH,
    conditions_label,
    model_alias,
    run_name,
)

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
