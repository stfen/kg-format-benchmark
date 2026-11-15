"""Benchmark question types: open (entity answers) and multiple choice (lettered options)."""

from kg_format_benchmark.models.questions.base import Question, QuestionKind
from kg_format_benchmark.models.questions.multiple_choice import MultipleChoiceQuestion
from kg_format_benchmark.models.questions.open_question import OpenQuestion
from kg_format_benchmark.models.questions.serialization import (
    question_from_dict,
    question_to_dict,
)

__all__ = [
    "MultipleChoiceQuestion",
    "OpenQuestion",
    "Question",
    "QuestionKind",
    "question_from_dict",
    "question_to_dict",
]
