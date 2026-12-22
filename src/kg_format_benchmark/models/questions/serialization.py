"""Convert questions to JSON-serializable dicts and back."""

import dataclasses
from typing import Any

from kg_format_benchmark.models.questions.base import Question, QuestionKind
from kg_format_benchmark.models.questions.multiple_choice import MultipleChoiceQuestion
from kg_format_benchmark.models.questions.open_question import OpenQuestion
from kg_format_benchmark.models.types import Triple

QUESTION_CLASSES: dict[QuestionKind, type[Question]] = {
    OpenQuestion.kind: OpenQuestion,
    MultipleChoiceQuestion.kind: MultipleChoiceQuestion,
}


def question_to_dict(question: Question) -> dict[str, Any]:
    """Convert a question to a JSON-serializable dict, tagged with its `kind`.

    Timeless triples are written as `[head, relation, tail]`, temporal ones with `start, end` appended.
    """
    data = {"kind": question.kind, **dataclasses.asdict(question)}
    data["subgraph"] = [list(triple) if triple.is_temporal else list(triple[:3]) for triple in question.subgraph]
    return data


def question_from_dict(data: dict[str, Any]) -> Question:
    """Rebuild a question from `question_to_dict` output; JSON lists become tuples, triples become `Triple`s."""
    question_class = QUESTION_CLASSES[QuestionKind(data["kind"])]
    fields: dict[str, Any] = {
        key: tuple(value) if isinstance(value, list) else value for key, value in data.items() if key != "kind"
    }
    fields["subgraph"] = tuple(Triple(*triple) for triple in fields["subgraph"])
    return question_class(**fields)
