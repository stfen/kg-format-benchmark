"""Run configuration: which benchmarks, questions, models and conditions to run, loaded from YAML."""

from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.llm.backends import Backend
from kg_format_benchmark.llm.budget_forcing import DEFAULT_THINKING_BUDGET
from kg_format_benchmark.llm.catalog import KNOWN_MODELS
from kg_format_benchmark.llm.device import Offload
from kg_format_benchmark.llm.loops import MAX_PERIOD, MIN_REPEATS, MIN_SPAN, LoopGuard
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation, Variant, canonical_noise

DEFAULT_RUN_NAME = "{timestamp}_{name}_{benchmarks}_{questions}q_{models}_{conditions}"
RUN_NAME_FIELDS = ("timestamp", "name", "benchmarks", "questions", "models", "conditions", "max_new_tokens", "device", "order")
THINKING_SUFFIX = "+thinking"
REMOVED_SETTINGS = frozenset({"kge_dir"})  # top-level keys older saved configs may still have


class StrictModel(BaseModel):
    """Immutable config section that rejects unknown keys, so typos fail loudly instead of being ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class QuestionSelection(StrictModel):
    """Which questions of a benchmark's slice to run: explicit ids, the first `limit` ones, or all."""

    questions: tuple[str, ...] | None = None
    limit: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def ids_or_limit(self) -> Self:
        """Reject giving both an id list and a limit."""
        if self.questions is not None and self.limit is not None:
            raise ValueError("give either `questions` or `limit`, not both")
        return self


class ModelSpec(StrictModel):
    """A model to run, by Hugging Face Hub id.

    `alias` is its short name in run folder names; `thinking` switches the chat template's reasoning
    mode on; `released` is needed for models not in `llm.catalog.KNOWN_MODELS` (contamination check);
    `max_new_tokens` overrides the generation settings for this model only; `offload: per_layer_embeddings`
    keeps the per-layer embedding table on the CPU (Gemma 4 E4B on a 12 GB GPU).
    """

    name: str
    alias: str | None = None
    thinking: bool = False
    released: date | None = None
    max_new_tokens: int | None = Field(default=None, ge=1)
    offload: Offload | None = None

    @property
    def key(self) -> str:
        """The model's identity in result files: its Hub id, with '+thinking' when reasoning is on."""
        return self.name + (THINKING_SUFFIX if self.thinking else "")

    @property
    def release_date(self) -> date | None:
        """The configured release date, else the catalog's, else None."""
        if self.released is not None:
            return self.released
        info = KNOWN_MODELS.get(self.name)
        return info.released if info else None


class LoopGuardSettings(StrictModel):
    """The loop guard of the thinking phase: what counts as a loop (see `llm.loops.find_loop`), and whether it is on."""

    enabled: bool = True
    min_repeats: int = Field(default=MIN_REPEATS, ge=2)
    max_period: int = Field(default=MAX_PERIOD, ge=1)
    min_span: int = Field(default=MIN_SPAN, ge=1)

    def guard(self) -> LoopGuard | None:
        """The guard to give a thinking model, or None when it is switched off."""
        return LoopGuard(self.min_repeats, self.max_period, self.min_span) if self.enabled else None


class GenerationSettings(StrictModel):
    """Decoding settings shared by every model and condition (decoding itself is always greedy).

    `max_new_tokens` is the answer budget. Models with `thinking: true` first think for at most
    `thinking_max_new_tokens` tokens, or until `loop_guard` finds the thinking looping (it is then cut after
    the loop's first copy); the thinking is then closed for them and they answer with the answer budget
    (budget forcing, see `llm.budget_forcing`). `backend` and `batch_size` choose how replies are decoded
    (see `llm.backends`); they hold for every model and condition of the run.
    """

    max_new_tokens: int = Field(default=48, ge=1)
    thinking_max_new_tokens: int = Field(default=DEFAULT_THINKING_BUDGET, ge=1)
    loop_guard: LoopGuardSettings = LoopGuardSettings()
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"  # auto: bfloat16 on CUDA, float16 on MPS, float32 on CPU
    backend: Backend = "hf"
    batch_size: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def batches_need_a_batching_backend(self) -> Self:
        """Reject `batch_size` above 1 with the `hf` backend, which answers one prompt at a time."""
        if self.backend == "hf" and self.batch_size > 1:
            raise ValueError("batch_size > 1 needs backend hf_batched or vllm")
        return self


class SubgraphSettings(StrictModel):
    """Which subgraph variants every question is asked with: the cartesian product of seeds, noise levels and ablations.

    A seed chooses the distractors and the triple order; `noise` is `fill_to_40` or `r<ratio>`
    (`ratio * |evidence|` distractors); `ablation` leaves evidence triples out (see `models.variants`).
    """

    seeds: tuple[int, ...] = (0,)
    noise: tuple[str, ...] = (FILL_TO_40,)
    ablation: tuple[Ablation, ...] = (Ablation.NONE,)

    @field_validator("seeds")
    @classmethod
    def valid_seeds(cls, seeds: tuple[int, ...]) -> tuple[int, ...]:
        """Reject an empty or repeated seed list and negative seeds."""
        if any(seed < 0 for seed in seeds):
            raise ValueError("subgraph seeds must not be negative")
        return _distinct(seeds, "seeds")

    @field_validator("noise")
    @classmethod
    def valid_noise(cls, noise: tuple[str, ...]) -> tuple[str, ...]:
        """Write every noise level canonically (`r2.0` -> `r2`); reject unknown, empty or repeated levels."""
        return _distinct(tuple(canonical_noise(level) for level in noise), "noise")

    @field_validator("ablation")
    @classmethod
    def valid_ablation(cls, ablation: tuple[Ablation, ...]) -> tuple[Ablation, ...]:
        """Reject an empty or repeated ablation list."""
        return _distinct(ablation, "ablation")


def _distinct[Value](values: tuple[Value, ...], name: str) -> tuple[Value, ...]:
    """The values, if there is at least one and none repeats; raises `ValueError` otherwise."""
    if not values or len(set(values)) != len(values):
        raise ValueError(f"subgraph {name} must be non-empty and without repeats")
    return values


class OutputSettings(StrictModel):
    """Where run folders go and how they are named; see `RUN_NAME_FIELDS` for the placeholders."""

    dir: Path = Path("runs")
    run_name: str = DEFAULT_RUN_NAME

    @field_validator("run_name")
    @classmethod
    def known_placeholders(cls, template: str) -> str:
        """Reject templates with placeholders other than `RUN_NAME_FIELDS`."""
        try:
            template.format(**dict.fromkeys(RUN_NAME_FIELDS, ""))
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError(f"unknown placeholder {error} in run_name; available: {', '.join(RUN_NAME_FIELDS)}") from error
        return template


class RunConfig(StrictModel):
    """One experiment: every selected question x every subgraph variant x every model x every condition.

    Every model must have been released before every benchmark of the run, so the questions cannot
    be in the model's training data.
    """

    name: str = Field(pattern=r"^[\w.-]+$")
    description: str = ""
    slices_dir: Path = Path("data/slices")
    aliases_dir: Path = Path("data/aliases")  # answer aliases; a missing file means no aliases
    verbalization_dir: Path = Path("data/verbalization")  # relation templates of the natural_language condition
    benchmarks: dict[BenchmarkName, QuestionSelection] = Field(min_length=1)
    models: tuple[ModelSpec, ...] = Field(min_length=1)
    conditions: tuple[Condition, ...] = tuple(Condition)
    triple_order: TripleOrder = TripleOrder.AS_BUILT
    subgraph: SubgraphSettings = SubgraphSettings()
    generation: GenerationSettings = GenerationSettings()
    output: OutputSettings = OutputSettings()

    @field_validator("benchmarks", mode="before")
    @classmethod
    def empty_selection_means_all(cls, benchmarks: Any) -> Any:
        """Allow `HiddenPathQA:` with no value, meaning every question of the slice."""
        if isinstance(benchmarks, dict):
            return {name: {} if selection is None else selection for name, selection in benchmarks.items()}
        return benchmarks

    @field_validator("models", mode="before")
    @classmethod
    def plain_model_names(cls, models: Any) -> Any:
        """Allow a model to be given as just its Hub id."""
        if isinstance(models, list | tuple):
            return [{"name": model} if isinstance(model, str) else model for model in models]
        return models

    @field_validator("conditions", mode="before")
    @classmethod
    def all_conditions(cls, conditions: Any) -> Any:
        """Allow `conditions: all`."""
        return list(Condition) if conditions == "all" else conditions

    @field_validator("conditions")
    @classmethod
    def distinct_conditions(cls, conditions: tuple[Condition, ...]) -> tuple[Condition, ...]:
        """Reject an empty or repeated condition list."""
        if not conditions or len(set(conditions)) != len(conditions):
            raise ValueError("conditions must be non-empty and without repeats")
        return conditions

    @model_validator(mode="after")
    def models_are_valid(self) -> Self:
        """Reject repeated models, thinking on models that cannot think, and models newer than a benchmark."""
        problems: list[str] = []
        keys = [model.key for model in self.models]
        if len(set(keys)) != len(keys):
            problems.append("a model appears twice with the same thinking setting")
        for model in self.models:
            info = KNOWN_MODELS.get(model.name)
            if model.thinking and info is not None and not info.supports_thinking:
                problems.append(f"{model.name} has no thinking mode")
            if model.offload and self.generation.backend == "vllm":
                problems.append(f"{model.name}: the vllm backend cannot offload")
            problems += _contamination_problems(model, self.benchmarks)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def variants(self) -> list[Variant]:
        """Every subgraph variant of the run, seed by seed, then noise level, then ablation."""
        settings = self.subgraph
        return [
            Variant(seed, noise, ablation.value)
            for seed in settings.seeds
            for noise in settings.noise
            for ablation in settings.ablation
        ]

    def max_new_tokens_for(self, model: ModelSpec) -> int:
        """The answer budget of one model: its own override, else the shared one (thinking comes on top)."""
        return model.max_new_tokens if model.max_new_tokens is not None else self.generation.max_new_tokens

    def thinking_budget_for(self, model: ModelSpec) -> int | None:
        """The thinking budget of a thinking model; None for models without thinking."""
        return self.generation.thinking_max_new_tokens if model.thinking else None

    def loop_guard_for(self, model: ModelSpec) -> LoopGuard | None:
        """The loop guard of a thinking model; None for models without thinking or with the guard off."""
        return self.generation.loop_guard.guard() if model.thinking else None

    def with_limit(self, limit: int) -> "RunConfig":
        """The same config with at most `limit` questions per benchmark (for quick trial runs)."""
        benchmarks = {
            name: QuestionSelection(questions=selection.questions[:limit])
            if selection.questions is not None
            else QuestionSelection(limit=min(limit, selection.limit or limit))
            for name, selection in self.benchmarks.items()
        }
        return self.model_copy(update={"benchmarks": benchmarks})


def _contamination_problems(model: ModelSpec, benchmarks: dict[BenchmarkName, QuestionSelection]) -> list[str]:
    """Why a model may already know some of the benchmarks: unknown release date or released after them."""
    released = model.release_date
    if released is None:
        return [f"release date of {model.name} unknown: add `released: YYYY-MM-DD` to the model"]
    return [
        f"{name} (released {BENCHMARKS[name].released}) is not newer than {model.name} (released {released}),"
        " so it may be in the model's training data"
        for name in benchmarks
        if BENCHMARKS[name].released <= released
    ]


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML run config; raises `pydantic.ValidationError` listing every problem."""
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_saved_config(path: Path) -> RunConfig:
    """Read the config saved in a run folder, dropping top-level settings that were removed after the run was made.

    A saved config without `generation.loop_guard` is from before the guard existed, so the run had none: it
    gets `enabled: false`. Every other key is still validated strictly, so a saved config never runs with a typo.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    generation = data.get("generation") or {}
    if "loop_guard" not in generation:
        data["generation"] = {**generation, "loop_guard": {"enabled": False}}
    return RunConfig.model_validate({key: value for key, value in data.items() if key not in REMOVED_SETTINGS})


def dump_config(config: RunConfig) -> str:
    """The config as YAML, with every default filled in, in field order."""
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
