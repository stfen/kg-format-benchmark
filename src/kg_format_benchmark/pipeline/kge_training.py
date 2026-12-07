"""Train the KG embedding artifacts from a YAML config: TransE once, then one soft-prompt encoder per model.

Example (`configs/kge.yaml`):

    name: kge
    benchmarks: [BioStrat-QA, HiddenPathQA, ChronoQG]
    models: [Qwen/Qwen3.5-0.8B]
    transe: {dimension: 64, epochs: 100}
    encoder: {epochs: 3, learning_rate: 0.0001}
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.build import training_slice_path
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.kge import (
    TransESettings,
    encoder_path,
    load_transe,
    save_encoder,
    save_transe,
    train_transe,
    transe_path,
)
from kg_format_benchmark.kge.training import EncoderTrainingSettings, train_encoder
from kg_format_benchmark.llm import HuggingFaceLLM
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import OpenQuestion, Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.pipeline.config import GenerationSettings, StrictModel
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME, setup_logging

logger = logging.getLogger(f"{LOGGER_NAME}.kge")


class TransESection(StrictModel):
    """TransE hyperparameters in the config (see `kge.transe.TransESettings`)."""

    dimension: int = Field(default=64, ge=1)
    epochs: int = Field(default=100, ge=1)
    batch_size: int = Field(default=1024, ge=1)
    learning_rate: float = Field(default=0.01, gt=0)
    margin: float = Field(default=1.0, gt=0)
    norm: int = Field(default=1, ge=1, le=2)
    seed: int = 0


class EncoderSection(StrictModel):
    """Soft-prompt encoder hyperparameters in the config (see `kge.training.EncoderTrainingSettings`)."""

    epochs: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    accumulation_steps: int = Field(default=8, ge=1)
    projection_size: int = Field(default=512, ge=1)
    max_target_answers: int = Field(default=5, ge=1)
    seed: int = 0


class KgeTrainingConfig(StrictModel):
    """What to train: TransE over the benchmarks' triples and an encoder for each model."""

    name: str = Field(pattern=r"^[\w.-]+$")
    slices_dir: Path = Path("data/slices")
    kge_dir: Path = Path("data/kge")
    benchmarks: tuple[BenchmarkName, ...] = DEFAULT_BENCHMARKS
    models: tuple[str, ...] = Field(min_length=1)
    triple_order: TripleOrder = TripleOrder.AS_BUILT  # use the order of the runs the encoder is meant for
    transe: TransESection = TransESection()
    encoder: EncoderSection = EncoderSection()
    generation: GenerationSettings = GenerationSettings()

    @field_validator("models", mode="before")
    @classmethod
    def model_names(cls, models: Any) -> Any:
        """Accept `{name: ...}` entries as in run configs, keeping only the Hub id."""
        if isinstance(models, list | tuple):
            return [model["name"] if isinstance(model, dict) else model for model in models]
        return models


def load_kge_config(path: Path) -> KgeTrainingConfig:
    """Read and validate a KG embedding training config."""
    return KgeTrainingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def kge_triples(config: KgeTrainingConfig) -> list[Triple]:
    """Every triple of the evaluation and training slices of the configured benchmarks.

    The KG embedding covers every entity a run can show; times are dropped (TransE has none).
    """
    questions = [
        question
        for name in config.benchmarks
        for path in (config.slices_dir / f"{name}.jsonl", training_slice_path(config.slices_dir, name))
        if path.exists()
        for question in read_slice(path)
    ]
    return sorted({Triple(*triple[:3]) for question in questions for triple in question.subgraph})


def training_questions(config: KgeTrainingConfig) -> list[OpenQuestion]:
    """The open questions of every configured benchmark's training slice."""
    questions: list[Question] = []
    for name in config.benchmarks:
        path = training_slice_path(config.slices_dir, name)
        if not path.exists():
            raise FileNotFoundError(f"training slice {path} not found; build it with `uv run kgfb slices --split train`")
        questions += read_slice(path)
    return [question for question in questions if isinstance(question, OpenQuestion)]


def train_kge(config: KgeTrainingConfig, retrain: bool = False) -> None:
    """Train (or reuse) TransE, then an encoder per model; existing artifacts are kept unless `retrain`.

    Retraining TransE invalidates every encoder, so they are retrained too.
    """
    setup_logging()
    path = transe_path(config.kge_dir)
    reuse_transe = path.exists() and not retrain
    if reuse_transe:
        transe = load_transe(path)
        logger.info("TransE: reusing %s (%d entities)", path, len(transe.entities))
    else:
        triples = kge_triples(config)
        logger.info("TransE: training on %d triples", len(triples))
        transe = train_transe(triples, TransESettings(**config.transe.model_dump()))
        save_transe(path, transe)
        logger.info("TransE: saved %s (final loss %.3f)", path, transe.losses[-1])
    questions = training_questions(config)
    device = None if config.generation.device == "auto" else config.generation.device
    for model_name in _models_to_train(config, retrain=not reuse_transe):
        logger.info("%s: training the KG embedding encoder on %d questions", model_name, len(questions))
        with HuggingFaceLLM(model_name, device=device, dtype=config.generation.dtype) as llm:
            settings = EncoderTrainingSettings(**config.encoder.model_dump())
            encoder, metadata = train_encoder(llm, transe, questions, settings, config.triple_order)
            save_encoder(encoder_path(config.kge_dir, model_name), encoder, metadata)
        logger.info("%s: encoder saved to %s", model_name, encoder_path(config.kge_dir, model_name))


def _models_to_train(config: KgeTrainingConfig, retrain: bool) -> Sequence[str]:
    """Models without an encoder yet (all of them when retraining), each once."""
    models = list(dict.fromkeys(config.models))
    return models if retrain else [model for model in models if not encoder_path(config.kge_dir, model).exists()]
