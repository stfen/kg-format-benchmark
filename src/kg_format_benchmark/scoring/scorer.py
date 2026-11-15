"""Score a reply to any question, choosing the method by question type."""

from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion, Question
from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.choices import score_choice
from kg_format_benchmark.scoring.open_answers import score_entities


def score(reply: str, question: Question) -> Score:
    """Score a model's raw reply: option letter for multiple choice, entity list for open questions."""
    if isinstance(question, MultipleChoiceQuestion):
        return score_choice(reply, question.options, question.answer)
    if isinstance(question, OpenQuestion):
        return score_entities(reply, question.answers)
    raise TypeError(f"no scoring method for {type(question).__name__}")
