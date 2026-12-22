"""Run an experiment: every selected question x every subgraph variant x every model x every condition, into a run folder."""

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from kg_format_benchmark.aliases import alias_path, question_aliases, read_aliases
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import LLM, Generation, HuggingFaceLLM
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    Question,
)
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import Variant, answer_in_context, evidence_count, materialize, subgraph_sha256
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME, setup_logging
from kg_format_benchmark.pipeline.manifest import Manifest, end_manifest, model_entry, start_manifest
from kg_format_benchmark.pipeline.naming import run_name
from kg_format_benchmark.pipeline.records import PredictionKey, PredictionRecord, PromptRecord
from kg_format_benchmark.pipeline.run_dir import RunDirectory
from kg_format_benchmark.pipeline.summary import write_summary
from kg_format_benchmark.prompts import Prompt, build_prompt
from kg_format_benchmark.scoring import parse, score

type LLMFactory = Callable[..., LLM]  # called as factory(name, **_model_settings(config, model))

logger = logging.getLogger(f"{LOGGER_NAME}.runner")
PROGRESS_STEPS = 10  # progress lines per model


@dataclass(frozen=True)
class Task:
    """One generation to do: a question of a benchmark in a subgraph variant under a condition (the model is iterated outside)."""

    benchmark: BenchmarkName
    question: Question
    variant: Variant
    triples: tuple[Triple, ...]  # the variant's subgraph, from `materialize`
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


def start_run(config: RunConfig, name_suffix: str = "") -> RunDirectory:
    """Create a new run folder named after the config and save the config in it.

    Fails before creating anything if a question id is unknown.
    """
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
    tasks = _tasks(questions, config)
    run_dir.write_prompts(
        PromptRecord(task.benchmark, task.question.id, task.variant.id, task.condition, task.prompt.system, task.prompt.user)
        for task in tasks
    )
    manifest = start_manifest(run_dir.name, config, questions, run_dir.read_manifest())
    run_dir.write_manifest(manifest)
    logger.info(
        "run %s: %d questions x %d variants x %d models x %d conditions = %d generations",
        run_dir.name,
        sum(len(benchmark_questions) for benchmark_questions in questions.values()),
        len(config.variants()),
        len(config.models),
        len(config.conditions),
        len(tasks) * len(config.models),
    )
    try:
        for model in config.models:
            _run_model(run_dir, config, model, tasks, llm_factory, manifest)
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        run_dir.write_manifest(end_manifest(manifest, status, error))
        logger.error("run stopped: %r (resume with `uv run kgfb run --resume %s`)", error, run_dir.path)
        raise
    run_dir.write_manifest(end_manifest(manifest, "finished"))
    write_summary(run_dir)
    logger.info("done: %s (summary in %s)", run_dir.path, RunDirectory.SUMMARY_MARKDOWN)


def _model_settings(config: RunConfig, model: ModelSpec) -> dict[str, Any]:
    """The keyword arguments the LLM factory gets for one model: device, precision, thinking, token budgets, loop guard."""
    settings: dict[str, Any] = {
        "device": None if config.generation.device == "auto" else config.generation.device,
        "max_new_tokens": config.max_new_tokens_for(model),
        "thinking": model.thinking,
        "dtype": config.generation.dtype,
    }
    if model.thinking:
        settings["thinking_budget"] = config.thinking_budget_for(model)
        settings["loop_guard"] = config.loop_guard_for(model)
    if model.offload:
        settings["offload"] = model.offload
    return settings


def _tasks(questions: dict[BenchmarkName, list[Question]], config: RunConfig) -> list[Task]:
    """Every (question, variant, condition) with its prompt and answer aliases, grouped by benchmark, question and variant."""
    tasks: list[Task] = []
    for benchmark, benchmark_questions in questions.items():
        alias_table = read_aliases(alias_path(config.aliases_dir, benchmark))
        for question in benchmark_questions:
            aliases = question_aliases(question, alias_table)
            for variant in config.variants():
                triples = materialize(question, variant)
                tasks += [
                    Task(
                        benchmark,
                        question,
                        variant,
                        triples,
                        condition,
                        build_prompt(question, condition, config.triple_order, triples),
                        aliases,
                    )
                    for condition in config.conditions
                ]
    return tasks


def _run_model(
    run_dir: RunDirectory,
    config: RunConfig,
    model: ModelSpec,
    tasks: list[Task],
    llm_factory: LLMFactory,
    manifest: Manifest,
) -> None:
    """Load one model, answer every task it has not finished yet, and log a per-condition Hits@1."""
    done = run_dir.completed_keys()
    todo = [task for task in tasks if _key(task, model) not in done]
    if not todo:
        logger.info("%s: already finished, skipping", model.key)
        return
    logger.info("%s: loading (%d generations to do)", model.key, len(todo))
    started = time.perf_counter()
    with llm_factory(model.name, **_model_settings(config, model)) as llm:
        load_seconds = time.perf_counter() - started
        manifest["models"][model.key] = model_entry(config, model, llm, load_seconds)
        run_dir.write_manifest(manifest)
        logger.info("%s: loaded on %s in %.0fs (revision %s)", model.key, llm.device, load_seconds, llm.revision)
        hits_by_condition = _answer_all(run_dir, config, model, llm, todo, started)
    summary = "  ".join(f"{condition}={sum(hits) / len(hits):.2f}" for condition, hits in hits_by_condition.items())
    logger.info("%s: Hits@1 %s", model.key, summary)


def _key(task: Task, model: ModelSpec) -> PredictionKey:
    """The work-unit key of a task answered by a model, as in `PredictionRecord.key`."""
    return (task.benchmark, task.question.id, task.variant.id, model.key, task.condition)


def _answer_all(
    run_dir: RunDirectory, config: RunConfig, model: ModelSpec, llm: LLM, todo: list[Task], started: float
) -> dict[str, list[float]]:
    """Answer the tasks one by one, saving each record at once; returns the Hits@1 of the successful ones per condition."""
    hits_by_condition: defaultdict[str, list[float]] = defaultdict(list)
    step = max(1, len(todo) // PROGRESS_STEPS)
    for index, task in enumerate(todo, start=1):
        record = _predict(run_dir.name, llm, model, task, config)
        run_dir.append_prediction(record)
        if record.hits_at_1 is not None:
            hits_by_condition[task.condition].append(record.hits_at_1)
        logger.debug(
            "%s %s %s %s -> %r hits=%s",
            model.key,
            task.question.id,
            task.variant.id,
            task.condition,
            record.reply,
            record.hits_at_1,
        )
        if index % step == 0 or index == len(todo):
            logger.info("%s: %d/%d (%.0fs)", model.key, index, len(todo), time.perf_counter() - started)
    return hits_by_condition


def _predict(run: str, llm: LLM, model: ModelSpec, task: Task, config: RunConfig) -> PredictionRecord:
    """Ask the model one prompt and score the reply; a failing generation becomes a record with `error` set."""
    unanswered = _unanswered_record(run, llm, model, task, config)
    try:
        generation = llm.generate(task.prompt)
    except Exception as error:
        logger.exception("%s %s %s %s: generation failed", model.key, task.question.id, task.variant.id, task.condition)
        return replace(unanswered, error=repr(error))
    return _scored_record(unanswered, generation, task, llm.max_new_tokens)


def _unanswered_record(run: str, llm: LLM, model: ModelSpec, task: Task, config: RunConfig) -> PredictionRecord:
    """The record of a task before the model replies: what was asked, in which subgraph variant, and which model answers it."""
    question = task.question
    variant = task.variant
    evidence = evidence_count(question, task.triples)
    return PredictionRecord(
        run=run,
        benchmark=task.benchmark,
        question_id=question.id,
        variant=variant.id,
        kind=question.kind,
        condition=task.condition,
        model=model.key,
        model_name=model.name,
        thinking=model.thinking,
        model_revision=llm.revision,
        device=llm.device,
        gold=_gold(question),
        gold_aliases=task.aliases,
        subgraph_triples=len(task.triples),
        triple_order=str(config.triple_order),
        subgraph_seed=variant.seed,
        noise=variant.noise,
        ablation=variant.ablation,
        evidence_triples=evidence,
        distractor_triples=len(task.triples) - evidence,
        subgraph_sha256=subgraph_sha256(task.triples),
        answer_in_context=answer_in_context(task.triples, _answer_names(question, task.aliases)),
        meta=dict(question.meta),
    )


def _scored_record(record: PredictionRecord, generation: Generation, task: Task, max_new_tokens: int) -> PredictionRecord:
    """The record completed with the model's reply, its strict and alias scores, and its costs."""
    strict = score(generation.text, task.question)
    with_aliases = score(generation.text, task.question, task.aliases)
    return replace(
        record,
        reply=generation.text,
        parsed=parse(generation.text, task.question, task.aliases),
        hits_at_1=strict.hits_at_1,
        f1=strict.f1,
        hits_at_1_alias=with_aliases.hits_at_1,
        f1_alias=with_aliases.f1,
        reasoning=generation.reasoning,
        reasoning_tokens=generation.reasoning_tokens,
        thinking_forced=generation.thinking_forced,
        thinking_stop=generation.thinking_stop,
        loop_period=generation.loop_period,
        loop_start_token=generation.loop_start_token,
        reasoning_tokens_generated=generation.reasoning_tokens_generated,
        prompt_tokens=generation.prompt_tokens,
        completion_tokens=generation.completion_tokens,
        hit_max_new_tokens=_hit_max_new_tokens(generation, max_new_tokens),
        seconds=round(generation.seconds, 3),
    )


def _hit_max_new_tokens(generation: Generation, max_new_tokens: int) -> bool:
    """Whether the answer was cut off: as the backend says, else judged from the number of generated tokens."""
    if generation.truncated is not None:
        return generation.truncated
    return generation.completion_tokens >= max_new_tokens


def _gold(question: Question) -> tuple[str, ...]:
    """The accepted answers: the correct letter for multiple choice, the entity names otherwise."""
    if isinstance(question, MultipleChoiceQuestion):
        return (question.answer,)
    if isinstance(question, OpenQuestion):
        return question.answers
    raise TypeError(f"unknown question type {type(question).__name__}")


def _answer_names(question: Question, aliases: dict[str, tuple[str, ...]]) -> list[str]:
    """The names of the gold answers as they could appear in the triples, accepted aliases included."""
    return [*question.answer_names, *(alias for names in aliases.values() for alias in names)]
