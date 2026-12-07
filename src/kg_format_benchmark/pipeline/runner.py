"""Run an experiment: every selected question x every model x every condition, into a run folder."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kg_format_benchmark.aliases import alias_path, question_aliases, read_aliases
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.kge import SoftPromptEncoder, encoder_path, load_encoder
from kg_format_benchmark.llm import LLM, HuggingFaceLLM
from kg_format_benchmark.llm.huggingface import CHAT_TEMPLATE_DATE
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    Question,
)
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME, setup_logging
from kg_format_benchmark.pipeline.manifest import environment, file_sha256
from kg_format_benchmark.pipeline.naming import config_hash, run_name
from kg_format_benchmark.pipeline.records import PredictionRecord, PromptRecord
from kg_format_benchmark.pipeline.run_dir import RunDirectory
from kg_format_benchmark.pipeline.summary import write_summary
from kg_format_benchmark.prompts import Prompt, build_prompt
from kg_format_benchmark.scoring import parse, score

# called as factory(name, device=..., max_new_tokens=..., thinking=..., dtype=..., soft_prompt_encoder=...)
type LLMFactory = Callable[..., LLM]

logger = logging.getLogger(f"{LOGGER_NAME}.runner")
PROGRESS_STEPS = 10  # progress lines per model


@dataclass(frozen=True)
class Task:
    """One generation to do: a question of a benchmark under a condition (the model is iterated outside)."""

    benchmark: BenchmarkName
    question: Question
    condition: Condition
    prompt: Prompt
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)  # gold answer -> accepted other names


def select_questions(config: RunConfig) -> dict[BenchmarkName, list[Question]]:
    """Read each benchmark's slice and keep the configured questions, in slice order or in the given id order."""
    selected: dict[BenchmarkName, list[Question]] = {}
    for name, selection in config.benchmarks.items():
        path = config.slices_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"slice {path} not found; build it with `uv run kgfb slices`")
        questions = read_slice(path)
        if selection.questions is not None:
            by_id = {question.id: question for question in questions}
            unknown = [question_id for question_id in selection.questions if question_id not in by_id]
            if unknown:
                raise ValueError(f"{name}: unknown question ids {unknown}")
            questions = [by_id[question_id] for question_id in selection.questions]
        elif selection.limit is not None:
            questions = questions[: selection.limit]
        selected[name] = questions
    return selected


def missing_encoders(config: RunConfig) -> list[Path]:
    """Encoder files the run needs (kg_embedding condition) but that do not exist yet."""
    if Condition.KG_EMBEDDING not in config.conditions:
        return []
    paths = dict.fromkeys(encoder_path(config.kge_dir, model.name) for model in config.models)
    return [path for path in paths if not path.exists()]


def start_run(config: RunConfig, name_suffix: str = "") -> RunDirectory:
    """Create a new run folder named after the config and save the config in it.

    Fails before creating anything if a question id is unknown or a needed KG embedding encoder is missing.
    """
    question_count = sum(len(questions) for questions in select_questions(config).values())
    if missing := missing_encoders(config):
        raise FileNotFoundError(f"KG embedding encoders not trained yet: {', '.join(map(str, missing))}; "
                                "train them with `uv run kgfb train-kge`")
    run_dir = RunDirectory.create(config.output.dir, run_name(config, datetime.now(), question_count, name_suffix))
    run_dir.write_config(config)
    return run_dir


def run(run_dir: RunDirectory, llm_factory: LLMFactory = HuggingFaceLLM) -> None:
    """Run (or resume) the experiment saved in `run_dir`, then write its summary.

    Each model is loaded once and answers all its remaining tasks; finished generations from an
    earlier attempt are skipped. Generation errors are recorded and the run continues.
    """
    config = run_dir.read_config()
    setup_logging(run_dir.file(RunDirectory.LOG))
    questions = select_questions(config)
    tasks = _tasks(questions, config)
    run_dir.write_prompts(
        PromptRecord(task.benchmark, task.question.id, task.condition, task.prompt.system, task.prompt.user)
        for task in tasks
    )
    manifest = _start_manifest(run_dir, config, questions)
    logger.info("run %s: %d questions x %d models x %d conditions = %d generations",
                run_dir.name, len(tasks) // len(config.conditions), len(config.models), len(config.conditions),
                len(tasks) * len(config.models))
    try:
        for model in config.models:
            _run_model(run_dir, config, model, tasks, llm_factory, manifest)
    except BaseException as error:
        manifest |= {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     "finished_at": _now(), "error": repr(error)}
        run_dir.write_manifest(manifest)
        logger.error("run stopped: %r (resume with `uv run kgfb run --resume %s`)", error, run_dir.path)
        raise
    manifest |= {"status": "finished", "finished_at": _now(), "error": None}
    run_dir.write_manifest(manifest)
    write_summary(run_dir)
    logger.info("done: %s (summary in %s)", run_dir.path, RunDirectory.SUMMARY_MARKDOWN)


def _tasks(questions: dict[BenchmarkName, list[Question]], config: RunConfig) -> list[Task]:
    """Every (question, condition) pair with its prompt and answer aliases, grouped by benchmark and question."""
    tasks: list[Task] = []
    for benchmark, benchmark_questions in questions.items():
        alias_table = read_aliases(alias_path(config.aliases_dir, benchmark))
        for question in benchmark_questions:
            aliases = question_aliases(question, alias_table)
            tasks += [
                Task(benchmark, question, condition, build_prompt(question, condition, config.triple_order), aliases)
                for condition in config.conditions
            ]
    return tasks


def _run_model(
    run_dir: RunDirectory,
    config: RunConfig,
    model: ModelSpec,
    tasks: list[Task],
    llm_factory: LLMFactory,
    manifest: dict,
) -> None:
    """Load one model, answer every task it has not finished yet, and log a per-condition Hits@1."""
    done = run_dir.completed_keys()
    todo = [task for task in tasks if (task.benchmark, task.question.id, model.key, task.condition) not in done]
    if not todo:
        logger.info("%s: already finished, skipping", model.key)
        return
    logger.info("%s: loading (%d generations to do)", model.key, len(todo))
    started = time.perf_counter()
    device = None if config.generation.device == "auto" else config.generation.device
    encoder, encoder_info = _encoder(config, model)
    settings = {"device": device, "max_new_tokens": config.max_new_tokens_for(model), "thinking": model.thinking,
                "dtype": config.generation.dtype, "soft_prompt_encoder": encoder}
    if model.thinking:
        settings["thinking_budget"] = config.thinking_budget_for(model)
    with llm_factory(model.name, **settings) as llm:
        load_seconds = time.perf_counter() - started
        manifest["models"][model.key] = {"name": model.name, "thinking": model.thinking,
                                         "max_new_tokens": llm.max_new_tokens,
                                         "thinking_budget": config.thinking_budget_for(model), "revision": llm.revision,
                                         "device": llm.device, "load_seconds": round(load_seconds, 1),
                                         "released": str(model.release_date), "kg_embedding_encoder": encoder_info}
        run_dir.write_manifest(manifest)
        logger.info("%s: loaded on %s in %.0fs (revision %s)", model.key, llm.device, load_seconds, llm.revision)
        hits_by_condition: defaultdict[str, list[float]] = defaultdict(list)
        step = max(1, len(todo) // PROGRESS_STEPS)
        for index, task in enumerate(todo, start=1):
            record = _predict(run_dir.name, llm, model, task, config)
            run_dir.append_prediction(record)
            if record.error is None:
                hits_by_condition[task.condition].append(record.hits_at_1)
            logger.debug("%s %s %s -> %r hits=%s", model.key, task.question.id, task.condition, record.reply,
                         record.hits_at_1)
            if index % step == 0 or index == len(todo):
                logger.info("%s: %d/%d (%.0fs)", model.key, index, len(todo), time.perf_counter() - started)
    summary = "  ".join(f"{condition}={sum(hits) / len(hits):.2f}" for condition, hits in hits_by_condition.items())
    logger.info("%s: Hits@1 %s", model.key, summary)


def _encoder(config: RunConfig, model: ModelSpec) -> tuple[SoftPromptEncoder | None, dict | None]:
    """The model's trained KG embedding encoder and what to record about it, if the run uses KG embeddings."""
    if Condition.KG_EMBEDDING not in config.conditions:
        return None, None
    path = encoder_path(config.kge_dir, model.name)
    encoder, metadata = load_encoder(path)
    info = {"file": str(path), "sha256": file_sha256(path), "training_seconds": metadata.get("seconds"),
            "training_questions": len(metadata.get("training_questions", [])),
            "epoch_losses": metadata.get("epoch_losses")}
    return encoder, info


def _predict(run: str, llm: LLM, model: ModelSpec, task: Task, config: RunConfig) -> PredictionRecord:
    """Ask the model one prompt and score the reply; a failing generation becomes a record with `error` set."""
    question = task.question
    base = {
        "run": run,
        "benchmark": task.benchmark,
        "question_id": question.id,
        "kind": question.kind,
        "condition": task.condition,
        "model": model.key,
        "model_name": model.name,
        "thinking": model.thinking,
        "model_revision": llm.revision,
        "device": llm.device,
        "gold": _gold(question),
        "gold_aliases": task.aliases,
        "subgraph_triples": len(question.subgraph),
        "triple_order": str(config.triple_order),
        "meta": dict(question.meta),
    }
    try:
        generation = llm.generate(task.prompt)
    except Exception as error:
        logger.exception("%s %s %s: generation failed", model.key, question.id, task.condition)
        return PredictionRecord(**base, error=repr(error))
    strict = score(generation.text, question)
    with_aliases = score(generation.text, question, task.aliases)
    return PredictionRecord(
        **base,
        reply=generation.text,
        parsed=parse(generation.text, question, task.aliases),
        hits_at_1=strict.hits_at_1,
        f1=strict.f1,
        hits_at_1_alias=with_aliases.hits_at_1,
        f1_alias=with_aliases.f1,
        reasoning=generation.reasoning,
        reasoning_tokens=generation.reasoning_tokens,
        thinking_forced=generation.thinking_forced,
        prompt_tokens=generation.prompt_tokens,
        soft_tokens=generation.soft_tokens,
        completion_tokens=generation.completion_tokens,
        hit_max_new_tokens=(generation.truncated if generation.truncated is not None
                            else generation.completion_tokens >= llm.max_new_tokens),
        seconds=round(generation.seconds, 3),
    )


def _gold(question: Question) -> tuple[str, ...]:
    """The accepted answers: the correct letter for multiple choice, the entity names otherwise."""
    if isinstance(question, MultipleChoiceQuestion):
        return (question.answer,)
    if isinstance(question, OpenQuestion):
        return question.answers
    raise TypeError(f"unknown question type {type(question).__name__}")


def _start_manifest(run_dir: RunDirectory, config: RunConfig, questions: dict[BenchmarkName, list[Question]]) -> dict:
    """The manifest at the start of a run (or resume): environment, inputs and settings; models are added later."""
    previous = run_dir.read_manifest()
    manifest = {
        "run": run_dir.name,
        "status": "running",
        "config_hash": config_hash(config),
        "started_at": previous.get("started_at", _now()),
        "resumed_at": [*previous.get("resumed_at", []), _now()] if previous else [],
        "finished_at": None,
        "environment": environment(),
        "generation": {**config.generation.model_dump(), "decoding": "greedy",
                       "thinking": "budget forcing: thinking capped at thinking_max_new_tokens, then closed",
                       "chat_template_date": CHAT_TEMPLATE_DATE},
        "triple_order": str(config.triple_order),
        "slices": {
            name: {
                "file": str(config.slices_dir / f"{name}.jsonl"),
                "sha256": file_sha256(config.slices_dir / f"{name}.jsonl"),
                "questions": [question.id for question in benchmark_questions],
                "aliases": _alias_file_info(alias_path(config.aliases_dir, name)),
            }
            for name, benchmark_questions in questions.items()
        },
        "models": previous.get("models", {}),
    }
    run_dir.write_manifest(manifest)
    return manifest


def _alias_file_info(path: Path) -> dict | None:
    """Which alias file a benchmark used (None if it has none, so alias scores equal strict scores)."""
    return {"file": str(path), "sha256": file_sha256(path)} if path.exists() else None


def _now() -> str:
    """The current time in UTC, ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")
