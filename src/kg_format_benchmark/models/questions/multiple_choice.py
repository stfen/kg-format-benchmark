from collections.abc import Mapping
from dataclasses import dataclass

from kg_format_benchmark.models.questions.base import Question, QuestionKind


@dataclass(frozen=True, kw_only=True)
class MultipleChoiceQuestion(Question):
    """A question answered by picking one lettered option (LatamQA-Cine)."""

    kind = QuestionKind.MULTIPLE_CHOICE

    options: Mapping[str, str]  # option letter -> option text, e.g. {"A": "Louis Pasteur", ...}
    answer: str  # letter of the correct option

    @property
    def answer_names(self) -> tuple[str, ...]:
        """The text of the correct option."""
        return (self.options[self.answer],)
