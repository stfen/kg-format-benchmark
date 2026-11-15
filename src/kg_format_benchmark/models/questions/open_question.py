from dataclasses import dataclass

from kg_format_benchmark.models.questions.base import Question


@dataclass(frozen=True, kw_only=True)
class OpenQuestion(Question):
    """A question answered with free-text entity names (MetaQA, WebQSP, CWQ, BioStrat-QA)."""

    answers: tuple[str, ...]  # every accepted gold entity name
