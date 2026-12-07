"""Readable run folder names built from a timestamp and the run's parameters."""

import hashlib
import re
from datetime import datetime

from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.models.conditions import DEFAULT_CONDITIONS, Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig

BENCHMARK_ALIASES = {
    BenchmarkName.BIOSTRAT_QA: "bio",
    BenchmarkName.HIDDEN_PATH_QA: "hpqa",
    BenchmarkName.LATAMQA_CINE: "latam",
    BenchmarkName.CHRONOQG: "chrono",
}
CONDITION_ALIASES = {Condition.KG_EMBEDDING: "kge"}
ORDER_ALIASES = {TripleOrder.AS_BUILT: "shuffled", TripleOrder.GROUPED_BY_SUBJECT: "grouped"}
MAX_NAME_LENGTH = 100  # without the timestamp; longer names are shortened and end with a config hash
HASH_LENGTH = 6


def model_alias(model: ModelSpec) -> str:
    """The model's configured alias, else family + size from its Hub id ('Qwen/Qwen2.5-1.5B-Instruct' -> 'qwen1.5b').

    Without an alias, a model with thinking on gets '-think' ('Qwen/Qwen3.5-2B' -> 'qwen2b-think').
    """
    if model.alias:
        return slugify(model.alias)
    repository = model.name.split("/")[-1].lower()
    family = re.match(r"[a-z]+", repository)
    sizes = re.findall(r"(\d+(?:\.\d+)?)b(?![a-z])", repository)
    alias = f"{family.group()}{sizes[-1]}b" if family and sizes else slugify(repository)
    return f"{alias}-think" if model.thinking else alias


def conditions_label(conditions: tuple[Condition, ...]) -> str:
    """'all' for the default conditions (plus '-kge' with KG embeddings), else the chosen ones: 'nokg-json'."""
    extra = [condition for condition in conditions if condition not in DEFAULT_CONDITIONS]
    if set(DEFAULT_CONDITIONS) <= set(conditions):
        return "-".join(["all", *(_condition_label(condition) for condition in extra)])
    return "-".join(_condition_label(condition) for condition in conditions)


def _condition_label(condition: Condition) -> str:
    """Short name of a condition in run folder names: underscores dropped, KG embeddings as 'kge'."""
    return CONDITION_ALIASES.get(condition, condition.replace("_", ""))


def config_hash(config: RunConfig) -> str:
    """A short, stable fingerprint of the full config."""
    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()[:HASH_LENGTH]


def slugify(text: str) -> str:
    """Keep only characters that are safe in folder names; everything else becomes '-'."""
    return re.sub(r"[^\w.-]+", "-", text).strip("-")


def run_name(config: RunConfig, started: datetime, question_count: int, suffix: str = "") -> str:
    """Fill the config's `run_name` template, e.g. '2026-11-15_1602_pilot_bio-hpqa-latam_3q_qwen1.5b_all'.

    `suffix` marks command-line overrides (e.g. '_limit5'). If the name without the timestamp is
    longer than `MAX_NAME_LENGTH`, it is cut and ends with a hash of the config instead.
    """
    timestamp = started.strftime("%Y-%m-%d_%H%M")
    fields = {
        "timestamp": "\0",  # placeholder, so the length cap ignores the timestamp
        "name": config.name,
        "benchmarks": "-".join(BENCHMARK_ALIASES[name] for name in config.benchmarks),
        "questions": question_count,
        "models": "-".join(model_alias(model) for model in config.models),
        "conditions": conditions_label(config.conditions),
        "max_new_tokens": config.generation.max_new_tokens,
        "device": config.generation.device,
        "order": ORDER_ALIASES[config.triple_order],
    }
    name = slugify(config.output.run_name.format(**fields).replace("\0", "TIMESTAMP") + suffix)
    if len(name.replace("TIMESTAMP", "")) > MAX_NAME_LENGTH:
        name = f"{name[: MAX_NAME_LENGTH - HASH_LENGTH - 1].rstrip('_-')}_{config_hash(config)}"
    return name.replace("TIMESTAMP", timestamp)
