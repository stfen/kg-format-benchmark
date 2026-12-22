"""Fields shared by every kind of benchmark question."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from kg_format_benchmark.models.types import Triple


class QuestionKind(StrEnum):
    """How a question is answered; stored in slice files to know which class to rebuild."""

    OPEN = "open"
    MULTIPLE_CHOICE = "multiple_choice"


@dataclass(frozen=True, kw_only=True)
class Question:
    """One benchmark question with its fixed evidence and distractor pool; use a subclass for the answer type.

    `evidence` are the triples that answer the question (unique, in the source's order).
    `distractor_pool` are candidate distractors that cannot introduce another answer: first those that
    touch an evidence entity, then a fallback sample. Both are built once per question; the triples a
    prompt shows come from `models.variants.materialize`, so only the serialization changes between
    conditions.
    """

    kind: ClassVar[QuestionKind]

    id: str
    text: str
    q_entities: tuple[str, ...]  # topic entities the question is about
    evidence: tuple[Triple, ...]
    distractor_pool: tuple[Triple, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict)  # benchmark-specific extras, e.g. num_hops

    @property
    def answer_names(self) -> tuple[str, ...]:
        """The names of the correct answer entities, as they can appear in the triples."""
        raise NotImplementedError
