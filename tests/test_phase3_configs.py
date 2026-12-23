"""The phase-3 experiment configs: valid, decoded alike, and without repeated work across runs that are analysed together."""

from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from kg_format_benchmark.llm.catalog import DEFAULT_MODELS
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.pipeline.config import RunConfig, load_config

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "phase3"
EXPERIMENTS = ["main", "main_thinking", "main_thinking_seeds", "noise", "ablation", "ablation_thinking"]
GENERATED_UNITS_PER_MODEL = {  # as in the cost table of docs/phase3.md; `no_kg` is generated once per question
    "pilot": 180,
    "main": 4800,
    "main_thinking": 1800,
    "main_thinking_seeds": 3000,
    "noise": 27000,
    "ablation": 18000,
    "ablation_thinking": 1800,
}


def phase3_config(name: str) -> RunConfig:
    """The phase-3 config called `name`."""
    return load_config(CONFIG_DIR / f"{name}.yaml")


def generated_units(config: RunConfig) -> int:
    """How many replies one model generates: questions x variants x formats, plus `no_kg` once per question."""
    questions = sum(selection.limit or 100 for selection in config.benchmarks.values())
    formats = [condition for condition in config.conditions if condition is not Condition.NO_KG]
    return questions * (len(config.variants()) * len(formats) + (Condition.NO_KG in config.conditions))


def test_every_phase_3_config_is_covered_here():
    assert {path.stem for path in CONFIG_DIR.glob("*.yaml")} == set(GENERATED_UNITS_PER_MODEL) == {"pilot", *EXPERIMENTS}


@pytest.mark.parametrize("name", list(GENERATED_UNITS_PER_MODEL))
def test_phase_3_config_uses_the_campaign_settings(name):
    config = phase3_config(name)
    assert config.triple_order is TripleOrder.GROUPED_BY_SUBJECT
    assert config.generation == phase3_config("main").generation
    assert (config.generation.backend, config.generation.batch_size) == ("hf", 1)
    assert all((model.offload is not None) == (model.name == "google/gemma-4-E4B-it") for model in config.models)
    assert generated_units(config) == GENERATED_UNITS_PER_MODEL[name]


def test_the_experiments_share_no_work_unit():
    units = Counter(
        unit
        for config in map(phase3_config, EXPERIMENTS)
        for unit in product(
            (model.key for model in config.models), (variant.id for variant in config.variants()), config.conditions
        )
    )
    assert max(units.values()) == 1


def test_the_main_grid_covers_every_model_seed_and_condition():
    main, first, seeds = (phase3_config(name) for name in ("main", "main_thinking", "main_thinking_seeds"))
    assert set(main.conditions) == set(first.conditions) == set(Condition)
    assert {model.name for model in main.models} == {model.name for model in first.models} == set(DEFAULT_MODELS)
    assert [model.key for model in first.models] == [model.key for model in seeds.models]
    assert {variant.id for variant in main.variants()} == {
        variant.id for config in (first, seeds) for variant in config.variants()
    }
