"""Convert questions to JSON-serializable dicts and back (slice schema 2)."""

import dataclasses
from typing import Any

from kg_format_benchmark.models.questions.base import Question, QuestionKind
from kg_format_benchmark.models.questions.multiple_choice import MultipleChoiceQuestion
from kg_format_benchmark.models.questions.open_question import OpenQuestion
from kg_format_benchmark.models.types import Triple

SLICE_SCHEMA = 2  # 1: one fixed `subgraph` per question; 2: `evidence` + `distractor_pool`
TRIPLE_FIELDS = ("evidence", "distractor_pool")

QUESTION_CLASSES: dict[QuestionKind, type[Question]] = {
    OpenQuestion.kind: OpenQuestion,
    MultipleChoiceQuestion.kind: MultipleChoiceQuestion,
}


def question_to_dict(question: Question) -> dict[str, Any]:
    """Convert a question to a JSON-serializable dict, tagged with the slice `schema` and its `kind`.

    Timeless triples are written as `[head, relation, tail]`, temporal ones with `start, end` appended.
    """
    data = {"schema": SLICE_SCHEMA, "kind": question.kind, **dataclasses.asdict(question)}
    for name in TRIPLE_FIELDS:
        data[name] = [triple.as_list() for triple in getattr(question, name)]
    return data


def question_from_dict(data: dict[str, Any]) -> Question:
    """Rebuild a question from `question_to_dict` output; JSON lists become tuples, triples become `Triple`s.

    Raises `ValueError` for another slice schema (slices from before phase 3 have none, i.e. schema 1).
    """
    schema = data.get("schema", 1)
    if schema != SLICE_SCHEMA:
        raise ValueError(f"slice schema {schema}, expected {SLICE_SCHEMA}: rebuild the slice with `uv run kgfb slices`")
    question_class = QUESTION_CLASSES[QuestionKind(data["kind"])]
    fields: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value for key, value in data.items() if key not in ("schema", "kind")
    }
    for name in TRIPLE_FIELDS:
        fields[name] = tuple(Triple(*triple) for triple in fields[name])
    return question_class(**fields)
