"""HiddenPathQA: multi-domain Wikidata questions over 2-6 hop paths (NeurIPS 2026 D&B, arXiv 2611.11802)."""

import json
import random
import re
from collections.abc import Collection, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from kg_format_benchmark.benchmarks.distractors import distractor_pool, neighbour_index, question_rng, unique_evidence
from kg_format_benchmark.benchmarks.jsonl import read_jsonl
from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName, rows_by_id
from kg_format_benchmark.models.questions import OpenQuestion, QuestionKind
from kg_format_benchmark.models.types import Triple

HF_URL = "https://huggingface.co/datasets/suminJo/HiddenPathQA/resolve/main"
PATH_STEP = re.compile(r"\s*-->\s*\(\s*(.+?)\s*\)\s*-->\s*")  # 'A --> (relation) --> B'
PATH_LABEL = re.compile(r"^\s*Path\d+:\s*")  # two-path questions: 'Path1: ... || Path2: ...'
NONE_OPTION = "e"
SENTENCE_TYPE = "cause_and_effect"
CANDIDATE_FACTOR = 2  # sample extra questions in case some gold paths lack the answer
QUESTION_ID = re.compile(r'\{"question_id":\s*(\d+)')
WIKIDATA_ID = re.compile(r"Q\d+")
META_RELATIONS = frozenset(
    {
        "topic's main category",
        "category's main topic",
        "described by source",
        "on focus list of wikimedia project",
        "said to be the same as",
        "different from",
        "topic has template",
        "maintained by wikiproject",
    }
)


class HiddenPathQA(Benchmark):
    """Random questions turned from 5-option multiple choice into open answers (an entity name).

    The answer is the text of the correct option. Only questions where that text is an entity on
    the gold path are kept: `cause_and_effect` questions (options are sentences) and questions
    whose answer is option E "None" (the true entity is not given) are dropped.
    Evidence is the gold path; distractor candidates come from the question's released candidate paths,
    without Wikimedia bookkeeping relations, category/template pages and unlabelled ids.
    """

    name = BenchmarkName.HIDDEN_PATH_QA
    files = {f"hiddenpathqa/{file_name}": f"{HF_URL}/{file_name}" for file_name in ("benchmark.jsonl", "question_graphs.jsonl")}
    released = date(2026, 11, 9)  # arXiv 2611.11802
    question_kind = QuestionKind.OPEN

    def build_slice(
        self, raw_dir: Path, num_questions: int, question_seed: int, question_ids: Sequence[str] | None = None
    ) -> list[OpenQuestion]:
        """Sample answerable questions at random and give each its gold path triples and distractor pool."""
        eligible = [row for row in read_jsonl(raw_dir / "hiddenpathqa/benchmark.jsonl") if open_answer(row)]
        if question_ids is None:
            rng = random.Random(question_seed)
            candidates = rng.sample(eligible, min(CANDIDATE_FACTOR * num_questions, len(eligible)))
        else:
            candidates = rows_by_id(eligible, question_ids, _question_id)
            num_questions = len(candidates)
        graphs = _read_graphs(raw_dir / "hiddenpathqa/question_graphs.jsonl", {row["question_id"] for row in candidates})
        questions: list[OpenQuestion] = []
        for row in candidates:
            if len(questions) == num_questions:
                break
            if question := _question(row, graphs[row["question_id"]], question_seed):
                questions.append(question)
        return questions


def parse_path(path: str) -> list[Triple]:
    """Split a path string into triples: 'A --> (r1) --> B --> (r2) --> C' -> [(A, r1, B), (B, r2, C)].

    Relations are lowercased.
    """
    parts = PATH_STEP.split(path.strip())
    return [Triple(parts[index], parts[index + 1].lower(), parts[index + 2]) for index in range(0, len(parts) - 2, 2)]


def path_entities(path: str) -> list[str]:
    """Entities along a path string, in order; two-path strings ('Path1: ... || Path2: ...') are concatenated."""
    return [entity for part in path.split("||") for entity in PATH_STEP.split(PATH_LABEL.sub("", part).strip())[::2]]


def open_answer(row: dict[str, Any]) -> str | None:
    """The correct option's text if it can serve as an open answer, else None.

    It must be an entity on the question's path (case-insensitive) and not a bare Wikidata id.
    """
    if row["type"] == SENTENCE_TYPE or row["answer"] == NONE_OPTION:
        return None
    answer = row[row["answer"]].strip()
    on_path = answer.lower() in {entity.lower() for entity in path_entities(row["path"])}
    return answer if on_path and not WIKIDATA_ID.fullmatch(answer) else None


def is_noise_entity(name: str) -> bool:
    """Whether an entity is a bare Wikidata id, a category/template page or a Wikimedia page."""
    return bool(WIKIDATA_ID.fullmatch(name)) or name.startswith(("Category:", "Template:")) or "Wikimedia" in name


def is_clean_triple(triple: Triple) -> bool:
    """Whether a candidate triple is usable as a distractor (no meta relation, no noise entity)."""
    return triple.relation not in META_RELATIONS and not is_noise_entity(triple.head) and not is_noise_entity(triple.tail)


def _read_graphs(path: Path, question_ids: Collection[int]) -> dict[int, dict[str, Any]]:
    """Load the graphs of the given questions only; the file is ~2 GB, so other lines are not parsed."""
    graphs: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            match = QUESTION_ID.match(line)
            if match is None:
                raise ValueError(f"{path}: a line does not start with a question id")
            question_id = int(match.group(1))
            if question_id in question_ids:
                graphs[question_id] = json.loads(line)["graph"]
    return graphs


def _question_id(row: dict[str, Any]) -> str:
    """The slice's id of a benchmark row."""
    return f"hpqa-{row['question_id']}"


def _question(row: dict[str, Any], graph: dict[str, Any], question_seed: int) -> OpenQuestion | None:
    """Turn one benchmark row and its graph into a question; None if the gold triples miss the answer."""
    answer = open_answer(row)
    gold = unique_evidence(
        triple for start in graph["start_graphs"] for path in start["gold_paths"] for triple in parse_path(path)
    )
    gold_entities = {entity.lower() for triple in gold for entity in (triple.head, triple.tail)}
    if answer is None or answer.lower() not in gold_entities:
        return None
    pool = sorted({triple for path in graph["candidate_paths"] for triple in parse_path(path) if is_clean_triple(triple)})
    question_id = _question_id(row)
    given_entity = row["given_entity"]
    path_end = path_entities(row["path"])[-1]
    return OpenQuestion(
        id=question_id,
        text=row["question"],
        q_entities=(given_entity,) if isinstance(given_entity, str) else tuple(given_entity),
        evidence=gold,
        distractor_pool=distractor_pool(gold, pool, neighbour_index(pool), question_rng(question_seed, question_id)),
        answers=(answer,),
        meta={
            "question_type": row["type"],
            "num_hops": len(gold),
            "answer_position": "end" if answer.lower() == path_end.lower() else "intermediate",
            "source_answer_option": row["answer"].upper(),
        },
    )
