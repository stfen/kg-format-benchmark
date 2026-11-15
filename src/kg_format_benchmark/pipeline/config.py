"""Run configuration: which benchmarks, questions, models and conditions to run, loaded from YAML."""

from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.models.conditions import Condition

DEFAULT_RUN_NAME = "{timestamp}_{name}_{benchmarks}_{questions}q_{models}_{conditions}"
RUN_NAME_FIELDS = ("timestamp", "name", "benchmarks", "questions", "models", "conditions", "max_new_tokens", "device")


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
    """A model to run, by Hugging Face Hub id; `alias` is its short name in run folder names."""

    name: str
    alias: str | None = None


class GenerationSettings(StrictModel):
    """Decoding settings shared by every model and condition (decoding itself is always greedy)."""

    max_new_tokens: int = Field(default=48, ge=1)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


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
            raise ValueError(f"unknown placeholder {error} in run_name; available: {', '.join(RUN_NAME_FIELDS)}")
        return template


class RunConfig(StrictModel):
    """One experiment: every selected question x every model x every condition."""

    name: str = Field(pattern=r"^[\w.-]+$")
    description: str = ""
    slices_dir: Path = Path("data/slices")
    benchmarks: dict[BenchmarkName, QuestionSelection] = Field(min_length=1)
    models: tuple[ModelSpec, ...] = Field(min_length=1)
    conditions: tuple[Condition, ...] = tuple(Condition)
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

    def with_limit(self, limit: int) -> "RunConfig":
        """The same config with at most `limit` questions per benchmark (for quick trial runs)."""
        benchmarks = {
            name: QuestionSelection(questions=selection.questions[:limit])
            if selection.questions is not None
            else QuestionSelection(limit=min(limit, selection.limit or limit))
            for name, selection in self.benchmarks.items()
        }
        return self.model_copy(update={"benchmarks": benchmarks})


def load_config(path: Path) -> RunConfig:
    """Read and validate a YAML run config; raises `pydantic.ValidationError` listing every problem."""
    return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def dump_config(config: RunConfig) -> str:
    """The config as YAML, with every default filled in, in field order."""
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
