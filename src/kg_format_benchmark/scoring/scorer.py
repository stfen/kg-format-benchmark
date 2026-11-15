"""Score a reply to any question, choosing the method by question type."""

from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    Question,
)
from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.choices import extract_choice, score_choice
from kg_format_benchmark.scoring.open_answers import parse_entities, score_entities


def score(reply: str, question: Question) -> Score:
    """Score a model's raw reply: option letter for multiple choice, entity list for open questions."""
    if isinstance(question, MultipleChoiceQuestion):
        return score_choice(reply, question.options, question.answer)
    if isinstance(question, OpenQuestion):
        return score_entities(reply, question.answers)
    raise TypeError(f"no scoring method for {type(question).__name__}")


def parse(reply: str, question: Question) -> tuple[str, ...]:
    """What the scorer read from a reply: the chosen letter, or the normalized entity names.

    Empty when nothing usable was found, i.e. the model did not follow the answer format.
    """
    if isinstance(question, MultipleChoiceQuestion):
        choice = extract_choice(reply, question.options)
        return () if choice is None else (choice,)
    if isinstance(question, OpenQuestion):
        return tuple(parse_entities(reply))
    raise TypeError(f"no parsing method for {type(question).__name__}")
