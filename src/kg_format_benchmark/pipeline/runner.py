"""Run an experiment: every selected question x every model x every condition, into a run folder."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import LLM, HuggingFaceLLM
from kg_format_benchmark.llm.huggingface import CHAT_TEMPLATE_DATE
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    Question,
)
from kg_format_benchmark.pipeline.config import RunConfig
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME, setup_logging
from kg_format_benchmark.pipeline.manifest import environment, file_sha256
from kg_format_benchmark.pipeline.naming import config_hash, run_name
from kg_format_benchmark.pipeline.records import PredictionRecord, PromptRecord
from kg_format_benchmark.pipeline.run_dir import RunDirectory
from kg_format_benchmark.pipeline.summary import write_summary
from kg_format_benchmark.prompts import Prompt, build_prompt
from kg_format_benchmark.scoring import parse, score

type LLMFactory = Callable[..., LLM]  # called as factory(name, device=..., max_new_tokens=...)

logger = logging.getLogger(f"{LOGGER_NAME}.runner")
PROGRESS_STEPS = 10  # progress lines per model


@dataclass(frozen=True)
class Task:
    """One generation to do: a question of a benchmark under a condition (the model is iterated outside)."""

    benchmark: BenchmarkName
    question: Question
    condition: Condition
    prompt: Prompt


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


def start_run(config: RunConfig, name_suffix: str = "") -> RunDirectory:
    """Create a new run folder named after the config and save the config in it."""
    question_count = sum(len(questions) for questions in select_questions(config).values())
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
    tasks = _tasks(questions, config.conditions)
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
            _run_model(run_dir, config, model.name, tasks, llm_factory, manifest)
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


def _tasks(questions: dict[BenchmarkName, list[Question]], conditions: tuple[Condition, ...]) -> list[Task]:
    """Every (question, condition) pair with its prompt, grouped by benchmark and question."""
    return [
        Task(benchmark, question, condition, build_prompt(question, condition))
        for benchmark, benchmark_questions in questions.items()
        for question in benchmark_questions
        for condition in conditions
    ]


def _run_model(
    run_dir: RunDirectory,
    config: RunConfig,
    model_name: str,
    tasks: list[Task],
    llm_factory: LLMFactory,
    manifest: dict,
) -> None:
    """Load one model, answer every task it has not finished yet, and log a per-condition Hits@1."""
    done = run_dir.completed_keys()
    todo = [task for task in tasks if (task.benchmark, task.question.id, model_name, task.condition) not in done]
    if not todo:
        logger.info("%s: already finished, skipping", model_name)
        return
    logger.info("%s: loading (%d generations to do)", model_name, len(todo))
    started = time.perf_counter()
    device = None if config.generation.device == "auto" else config.generation.device
    with llm_factory(model_name, device=device, max_new_tokens=config.generation.max_new_tokens) as llm:
        load_seconds = time.perf_counter() - started
        manifest["models"][model_name] = {"revision": llm.revision, "device": llm.device,
                                          "load_seconds": round(load_seconds, 1)}
        run_dir.write_manifest(manifest)
        logger.info("%s: loaded on %s in %.0fs (revision %s)", model_name, llm.device, load_seconds, llm.revision)
        hits_by_condition: defaultdict[str, list[float]] = defaultdict(list)
        step = max(1, len(todo) // PROGRESS_STEPS)
        for index, task in enumerate(todo, start=1):
            record = _predict(run_dir.name, llm, task)
            run_dir.append_prediction(record)
            if record.error is None:
                hits_by_condition[task.condition].append(record.hits_at_1)
            logger.debug("%s %s %s -> %r hits=%s", model_name, task.question.id, task.condition, record.reply,
                         record.hits_at_1)
            if index % step == 0 or index == len(todo):
                logger.info("%s: %d/%d (%.0fs)", model_name, index, len(todo), time.perf_counter() - started)
    summary = "  ".join(f"{condition}={sum(hits) / len(hits):.2f}" for condition, hits in hits_by_condition.items())
    logger.info("%s: Hits@1 %s", model_name, summary)


def _predict(run: str, llm: LLM, task: Task) -> PredictionRecord:
    """Ask the model one prompt and score the reply; a failing generation becomes a record with `error` set."""
    question = task.question
    base = {
        "run": run,
        "benchmark": task.benchmark,
        "question_id": question.id,
        "kind": question.kind,
        "condition": task.condition,
        "model": llm.name,
        "model_revision": llm.revision,
        "device": llm.device,
        "gold": _gold(question),
        "subgraph_triples": len(question.subgraph),
        "meta": dict(question.meta),
    }
    try:
        generation = llm.generate(task.prompt)
    except Exception as error:
        logger.exception("%s %s %s: generation failed", llm.name, question.id, task.condition)
        return PredictionRecord(**base, error=repr(error))
    result = score(generation.text, question)
    return PredictionRecord(
        **base,
        reply=generation.text,
        parsed=parse(generation.text, question),
        hits_at_1=result.hits_at_1,
        f1=result.f1,
        prompt_tokens=generation.prompt_tokens,
        completion_tokens=generation.completion_tokens,
        hit_max_new_tokens=generation.completion_tokens >= llm.max_new_tokens,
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
                       "chat_template_date": CHAT_TEMPLATE_DATE},
        "slices": {
            name: {
                "file": str(config.slices_dir / f"{name}.jsonl"),
                "sha256": file_sha256(config.slices_dir / f"{name}.jsonl"),
                "questions": [question.id for question in benchmark_questions],
            }
            for name, benchmark_questions in questions.items()
        },
        "models": previous.get("models", {}),
    }
    run_dir.write_manifest(manifest)
    return manifest


def _now() -> str:
    """The current time in UTC, ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")
