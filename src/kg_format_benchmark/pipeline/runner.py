"""Run an experiment: every selected question x every subgraph variant x every model x every condition, into a run folder.

A run folder is worked on by sessions: one after another (night after night) or at the same time on several
stations that share the folder (D12). `schedule` decides which units a session does and when it stops, `run_dir`
and `locks` keep the sessions from writing into the same files, `canary` checks that they answer alike, and
`merge` gives readers one row per work unit.
"""

import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from kg_format_benchmark.aliases import alias_path, question_aliases, read_aliases
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import LLM, Generation
from kg_format_benchmark.llm.backends import BACKENDS
from kg_format_benchmark.llm.device import empty_cache
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import MissingTemplateError, RelationTemplates
from kg_format_benchmark.models.formats.verbalization import read_templates, verbalization_path
from kg_format_benchmark.models.formats.verbalization_check import check_templates, question_triples
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    Question,
)
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import Variant, answer_in_context, evidence_count, materialize, subgraph_sha256
from kg_format_benchmark.pipeline.canary import CANARY_SIZE, canary_file_name, check_canary, prompt_sha256
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.locks import ModelLock, lock_file_name
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME, setup_logging
from kg_format_benchmark.pipeline.manifest import end_session, model_entry, run_manifest, session_entry, slice_checksums
from kg_format_benchmark.pipeline.merge import union_rows
from kg_format_benchmark.pipeline.naming import run_name
from kg_format_benchmark.pipeline.records import PredictionKey, PredictionRecord, PromptRecord
from kg_format_benchmark.pipeline.run_dir import PredictionWriter, RunDirectory, row_key
from kg_format_benchmark.pipeline.schedule import Pacer, SessionOptions, StopRequests, round_robin, select_models
from kg_format_benchmark.pipeline.summary import write_summary
from kg_format_benchmark.prompts import Prompt, build_prompt
from kg_format_benchmark.scoring import parse, score

type LLMFactory = Callable[..., LLM]  # called as factory(name, **_model_settings(config, model))

logger = logging.getLogger(f"{LOGGER_NAME}.runner")
PROGRESS_STEPS = 10  # progress lines (and session manifest saves) per model
LOCKED = "locked"  # what `_run_model` returns for a model another live session holds
WINDOW_BATCHES = 4  # batches per window of units a batching backend gets, so it can group prompts by length


class SliceMismatchError(ValueError):
    """The slice, alias or template files changed since the run folder was created, so a resume would not match its rows."""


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

    def key(self, model: ModelSpec) -> PredictionKey:
        """The work-unit key of this task answered by `model`, as in `PredictionRecord.key`."""
        return (self.benchmark, self.question.id, self.variant.id, model.key, self.condition)


@dataclass
class Session:
    """One process working on a run folder: its name, manifest entry, durable predictions writer and stop requests."""

    run_dir: RunDirectory
    config: RunConfig
    options: SessionOptions
    session_id: str
    entry: dict[str, Any]
    writer: PredictionWriter
    stop: StopRequests

    @property
    def name(self) -> str:
        """`<station>-<session id>`, the name of the session's files."""
        return f"{self.options.station}-{self.session_id}"

    def save(self) -> None:
        """Write the session's manifest file."""
        self.run_dir.write_session(self.name, self.entry)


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


def relation_templates(
    config: RunConfig, questions: dict[BenchmarkName, list[Question]]
) -> dict[BenchmarkName, RelationTemplates]:
    """Each benchmark's relation templates if the run has the `natural_language` condition, else none.

    Raises `MissingTemplateError` listing every problem `kgfb verbalization check` would report for the
    questions' evidence and distractor pools (e.g. a relation without a template): there is no fallback wording.
    """
    if Condition.NATURAL_LANGUAGE not in config.conditions:
        return {}
    templates: dict[BenchmarkName, RelationTemplates] = {}
    problems: list[str] = []
    for name, selected in questions.items():
        path = verbalization_path(config.verbalization_dir, name)
        if not path.exists():
            problems.append(f"{path} not found")
            continue
        templates[name] = read_templates(path)
        problems += [f"{name}: {problem}" for problem in check_templates(templates[name], question_triples(selected)).problems]
    if problems:
        raise MissingTemplateError("natural_language cannot render every triple:\n" + "\n".join(problems))
    return templates


def start_run(config: RunConfig, name_suffix: str = "") -> RunDirectory:
    """Create a new run folder named after the config and save the config in it.

    Fails before creating anything if a question id is unknown or a relation has no template.
    """
    questions = select_questions(config)
    relation_templates(config, questions)
    question_count = sum(len(selected) for selected in questions.values())
    run_dir = RunDirectory.create(config.output.dir, run_name(config, datetime.now(), question_count, name_suffix))
    run_dir.write_config(config)
    return run_dir


def open_run(config: RunConfig, path: Path) -> RunDirectory:
    """The run folder `path` for `config`: created by the first call, resumed by later ones (on any station).

    Raises `run_dir.ConfigMismatchError` if `path` holds another config. Fails before creating anything if a
    question id is unknown or a relation has no template.
    """
    relation_templates(config, select_questions(config))
    run_dir, _ = RunDirectory.open(path, config)
    return run_dir


def run(run_dir: RunDirectory, llm_factory: LLMFactory | None = None, options: SessionOptions | None = None) -> str:
    """Work on the run saved in `run_dir` for one session and return how the session ended.

    'finished': every unit of the selected models (and shard) is done; 'paused': stopped before the deadline or
    after a stop signal (resume by running again); 'locked': done, except models another live session holds.
    Each model is loaded once, by `llm_factory` (default: the config's `generation.backend`); finished units of
    any earlier session are skipped, failed ones retried. The summary is written when the session finishes.
    """
    options = options or SessionOptions()
    config = run_dir.read_config()
    llm_factory = llm_factory or BACKENDS[config.generation.backend]
    session_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S.%f}-{os.getpid()}"  # sorts in start order
    entry = session_entry(options.station, session_id, options.describe())
    with run_dir.prediction_writer(f"{options.station}-{session_id}") as writer, StopRequests() as stop:
        session = Session(run_dir, config, options, session_id, entry, writer, stop)
        setup_logging(run_dir.session_log(session.name))
        session.save()
        try:
            tasks = _prepare(session)
            status, reason = _run_models(session, select_models(config, options.models), tasks, llm_factory)
        except BaseException as error:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            session.entry = end_session(session.entry, status, repr(error), error)
            session.save()
            logger.error("session stopped: %r (resume by running the same command again)", error)
            raise
    session.entry = end_session(session.entry | {"run_complete": _run_complete(run_dir, config, tasks)}, status, reason)
    session.save()
    logger.info("session %s: %s (%s)", session.name, status, reason)
    if status == "finished":
        write_summary(run_dir)
        logger.info("summary in %s", run_dir.file(RunDirectory.SUMMARY_MARKDOWN))
    return status


def _prepare(session: Session) -> list[Task]:
    """Check the slices against the run folder, save the prompts and return every task in work order."""
    run_dir, config = session.run_dir, session.config
    questions = select_questions(config)
    _check_slices(run_dir, config, questions)
    tasks = plan_tasks(questions, config)
    run_dir.write_prompts(
        PromptRecord(task.benchmark, task.question.id, task.variant.id, task.condition, task.prompt.system, task.prompt.user)
        for task in tasks
    )
    logger.info(
        "run %s, session %s %s: %d questions x %d variants x %d models x %d conditions = %d generations",
        run_dir.name,
        session.name,
        session.options.describe(),
        sum(len(benchmark_questions) for benchmark_questions in questions.values()),
        len(config.variants()),
        len(config.models),
        len(config.conditions),
        len(tasks) * len(config.models),
    )
    return tasks


def _check_slices(run_dir: RunDirectory, config: RunConfig, questions: dict[BenchmarkName, list[Question]]) -> None:
    """Write the run-level manifest if the folder has none; else refuse input files changed since it was written."""
    current = slice_checksums(config, questions)
    saved = run_dir.read_run_manifest()
    if not saved:
        run_dir.write_manifest(run_manifest(run_dir.name, config, questions))
        return
    changed = [
        name
        for name, inputs in saved.get("slices", {}).items()
        if name in current and _scoring_inputs(inputs) != _scoring_inputs(current[name])
    ]
    if changed:
        raise SliceMismatchError(f"slice, alias or template files changed since {run_dir.path} was created: {changed}")


def _scoring_inputs(inputs: dict[str, Any]) -> tuple[Any, ...]:
    """What a benchmark's saved results depend on: question ids and the checksums of the slice, alias and template files."""
    return inputs["sha256"], inputs["questions"], *((inputs.get(name) or {}).get("sha256") for name in ("aliases", "templates"))


def plan_tasks(questions: dict[BenchmarkName, list[Question]], config: RunConfig) -> list[Task]:
    """Every (question, variant, condition) with its prompt and aliases, in work order (D8).

    Round-robin over the benchmarks, question by question; within a question every variant, and within a variant
    every condition, so the units of a question stay together.
    """
    alias_tables = {benchmark: read_aliases(alias_path(config.aliases_dir, benchmark)) for benchmark in questions}
    templates = relation_templates(config, questions)
    order = round_robin([[(benchmark, question) for question in selected] for benchmark, selected in questions.items()])
    tasks: list[Task] = []
    for benchmark, question in order:
        aliases = question_aliases(question, alias_tables[benchmark])
        for variant in config.variants():
            triples = materialize(question, variant)
            tasks += [
                Task(
                    benchmark,
                    question,
                    variant,
                    triples,
                    condition,
                    build_prompt(question, condition, config.triple_order, triples, variant.seed, templates.get(benchmark)),
                    aliases,
                )
                for condition in config.conditions
            ]
    return tasks


def _run_models(session: Session, models: list[ModelSpec], tasks: list[Task], llm_factory: LLMFactory) -> tuple[str, str]:
    """Run the session's models one after another; the session's status and the reason it ended."""
    locked: list[str] = []
    for model in models:
        outcome = _run_model(session, model, tasks, llm_factory)
        if outcome == LOCKED:
            locked.append(model.key)
        elif outcome is not None:
            return "paused", outcome
    if locked:
        return "locked", f"held by another session: {', '.join(locked)}"
    return "finished", "every selected unit is done"


def _run_model(session: Session, model: ModelSpec, tasks: list[Task], llm_factory: LLMFactory) -> str | None:
    """Claim the model, load it once and answer its remaining units; why it stopped early, `LOCKED`, or None when done."""
    run_dir, options = session.run_dir, session.options
    pacer = Pacer(options.deadline, options.clock)
    if not pacer.has_time():
        return f"deadline {options.deadline}"
    lock_path = run_dir.file(RunDirectory.LOCKS_DIR) / lock_file_name(model.key, options.shard)
    lock = ModelLock(lock_path, options.station, session.session_id)
    holder = lock.acquire()
    if holder is not None:
        logger.warning("%s: held by %s, skipping", model.key, holder)
        return LOCKED
    try:
        rows = union_rows(run_dir.read_predictions()).rows
        done = {row_key(row) for row in rows if row["error"] is None}
        todo = [task for task in tasks if _in_shard(task, options) and task.key(model) not in done]
        if not todo:
            logger.info("%s: already finished, skipping", model.key)
            return None
        pacer.seconds = _generation_seconds(rows, model)
        return _load_and_answer(session, model, tasks, todo, rows, llm_factory, pacer, lock)
    finally:
        lock.release()


def _load_and_answer(
    session: Session,
    model: ModelSpec,
    tasks: list[Task],
    todo: list[Task],
    rows: list[dict[str, Any]],
    llm_factory: LLMFactory,
    pacer: Pacer,
    lock: ModelLock,
) -> str | None:
    """Load the model, check the canary, answer the units; why it stopped early, or None when done."""
    config = session.config
    logger.info("%s: loading (%d units to do)", model.key, len(todo))
    started = session.options.clock()
    with llm_factory(model.name, **_model_settings(config, model)) as llm:
        load_seconds = (session.options.clock() - started).total_seconds()
        session.entry["models"][model.key] = model_entry(config, model, llm, load_seconds)
        logger.info("%s: loaded on %s in %.0fs (revision %s)", model.key, llm.device, load_seconds, llm.revision)
        session.entry["canary"][model.key] = check_canary(
            llm,
            _canary_prompts(tasks),
            session.run_dir.file(RunDirectory.CANARY_DIR) / canary_file_name(model.key),
            {"station": session.options.station, "session": session.session_id},
        )
        session.save()
        generated = _generated_prompts(tasks, rows, model)
        return _answer_all(session, model, llm, todo, generated, pacer, lock)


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
    if config.generation.batch_size > 1:
        settings["batch_size"] = config.generation.batch_size
    return settings


def _answer_all(
    session: Session,
    model: ModelSpec,
    llm: LLM,
    todo: list[Task],
    generated: dict[str, tuple[PredictionKey, Generation]],
    pacer: Pacer,
    lock: ModelLock,
) -> str | None:
    """Answer the units window by window, writing each record durably in work order; why it stopped early, or None.

    A window is one unit, or for a batching backend `WINDOW_BATCHES` batches of consecutive units.
    """
    hits_by_condition: defaultdict[str, list[float]] = defaultdict(list)
    step = max(1, len(todo) // PROGRESS_STEPS)
    clock = session.options.clock
    size = llm.batch_size if llm.batch_size == 1 else llm.batch_size * WINDOW_BATCHES
    for start in range(0, len(todo), size):
        window = todo[start : start + size]
        reason = _stop_reason(session, pacer, lock, len(window))
        if reason is not None:
            logger.info("%s: stopping before unit %d/%d: %s", model.key, start + 1, len(todo), reason)
            session.save()
            return reason
        started = clock()
        records = _answer_window(session, llm, model, window, generated)
        fresh = sum(record.reused_from is None for record in records)
        unit_seconds = (clock() - started).total_seconds() / fresh if fresh else 0.0
        for index, (task, record) in enumerate(zip(window, records, strict=True), start=start + 1):
            session.writer.write(record)
            if record.reused_from is None:
                pacer.record(unit_seconds)
            session.entry["units_done"] += 1
            session.entry["units_reused"] += record.reused_from is not None
            if record.hits_at_1 is not None:
                hits_by_condition[task.condition].append(record.hits_at_1)
            logger.debug(
                "%s %s -> %r hits=%s reused=%s",
                model.key,
                "/".join(task.key(model)),
                record.reply,
                record.hits_at_1,
                record.reused_from,
            )
            if index % step == 0 or index == len(todo):
                logger.info("%s: %d/%d (mean %.1fs per generation)", model.key, index, len(todo), pacer.mean_seconds)
                session.save()
    summary = "  ".join(f"{condition}={sum(hits) / len(hits):.2f}" for condition, hits in hits_by_condition.items())
    logger.info("%s: Hits@1 %s", model.key, summary)
    return None


def _stop_reason(session: Session, pacer: Pacer, lock: ModelLock, units: int) -> str | None:
    """Why the session must stop before the next `units` units (a stop signal, a lost lock, the deadline), or None."""
    if session.stop.signal_name is not None:
        return f"signal {session.stop.signal_name}"
    if lock.lost:
        return "lock lost"
    if not pacer.has_time(units):
        return f"deadline {session.options.deadline} (mean {pacer.mean_seconds:.1f}s per generation)"
    return None


def _answer_window(
    session: Session, llm: LLM, model: ModelSpec, window: list[Task], generated: dict[str, tuple[PredictionKey, Generation]]
) -> list[PredictionRecord]:
    """The records of consecutive units, in order: the reply to an identical prompt this model already gave, else a new one.

    The new prompts of the window are generated together, each distinct prompt once; if that fails, each of their
    units gets an error record.
    """
    unanswered = [
        replace(
            _unanswered_record(session.run_dir.name, llm, model, task, session.config),
            station=session.options.station,
            session=session.session_id,
        )
        for task in window
    ]
    digests = [prompt_sha256(task.prompt) for task in window]
    new: dict[str, Task] = {}
    for task, digest in zip(window, digests, strict=True):
        if digest not in generated:
            new.setdefault(digest, task)
    try:
        generations = _generate(llm, [task.prompt for task in new.values()]) if new else []
    except Exception as error:
        logger.exception("%s %s: generation failed", model.key, ", ".join("/".join(task.key(model)) for task in new.values()))
        generations, failure = [], repr(error)
    else:
        failure = None
    for (digest, task), generation in zip(new.items(), generations, strict=False):
        generated[digest] = (task.key(model), generation)
    records: list[PredictionRecord] = []
    for task, digest, record in zip(window, digests, unanswered, strict=True):
        if digest not in generated:
            records.append(replace(record, error=failure))
            continue
        source, generation = generated[digest]
        scored = _scored_record(record, generation, task, llm.max_new_tokens)
        records.append(scored if source == task.key(model) else replace(scored, reused_from=source))
    return records


def _generate(llm: LLM, prompts: list[Prompt]) -> list[Generation]:
    """Generate the replies; after running out of GPU memory, empty the cache and try once more."""
    try:
        return llm.generate_batch(prompts)
    except torch.OutOfMemoryError:
        logger.warning("out of memory: emptying the cache and trying once more")
        empty_cache(llm.device)
        return llm.generate_batch(prompts)


def _generated_prompts(
    tasks: list[Task], rows: Iterable[dict[str, Any]], model: ModelSpec
) -> dict[str, tuple[PredictionKey, Generation]]:
    """The prompts this model already answered in earlier sessions, with the unit and generation that answered each."""
    by_key = {row_key(row): row for row in rows if row["error"] is None and row.get("reused_from") is None}
    generated: dict[str, tuple[PredictionKey, Generation]] = {}
    for task in tasks:
        row = by_key.get(task.key(model))
        if row is not None:
            generated.setdefault(prompt_sha256(task.prompt), (task.key(model), _generation_of(row)))
    return generated


def _generation_of(row: dict[str, Any]) -> Generation:
    """The generation a saved prediction row holds."""
    return Generation(
        text=row["reply"],
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        seconds=row["seconds"],
        reasoning=row.get("reasoning"),
        reasoning_tokens=row.get("reasoning_tokens"),
        thinking_forced=row.get("thinking_forced"),
        truncated=row.get("hit_max_new_tokens"),
        thinking_stop=row.get("thinking_stop"),
        loop_period=row.get("loop_period"),
        loop_start_token=row.get("loop_start_token"),
        reasoning_tokens_generated=row.get("reasoning_tokens_generated"),
    )


def _generation_seconds(rows: Iterable[dict[str, Any]], model: ModelSpec) -> list[float]:
    """How long the model's earlier generations took, to pace the session from its first unit on."""
    return [
        row["seconds"]
        for row in rows
        if row["model"] == model.key
        and row["error"] is None
        and row.get("reused_from") is None
        and row.get("seconds") is not None
    ]


def _canary_prompts(tasks: list[Task]) -> list[tuple[str, Prompt]]:
    """The first `CANARY_SIZE` distinct prompts in work order, labelled with their unit (the same for every model)."""
    prompts: dict[str, tuple[str, Prompt]] = {}
    for task in tasks:
        label = "/".join((task.benchmark, task.question.id, task.variant.id, task.condition))
        prompts.setdefault(prompt_sha256(task.prompt), (label, task.prompt))
        if len(prompts) == CANARY_SIZE:
            break
    return list(prompts.values())


def _in_shard(task: Task, options: SessionOptions) -> bool:
    """Whether the task's question belongs to the session's shard (every question without one)."""
    return options.shard is None or options.shard.contains(task.benchmark, task.question.id)


def _run_complete(run_dir: RunDirectory, config: RunConfig, tasks: list[Task]) -> bool:
    """Whether every unit of the run (all models, all shards) has a successful row."""
    done = run_dir.completed_keys()
    return all(task.key(model) in done for model in config.models for task in tasks)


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
