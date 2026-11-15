from dataclasses import dataclass

from kg_format_benchmark.models.questions.base import Question, QuestionKind


@dataclass(frozen=True, kw_only=True)
class OpenQuestion(Question):
    """A question answered with free-text entity names (BioStrat-QA, HiddenPathQA)."""

    kind = QuestionKind.OPEN

    answers: tuple[str, ...]  # every accepted gold entity name
