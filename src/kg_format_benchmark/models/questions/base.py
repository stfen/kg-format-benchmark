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
    """One benchmark question with its fixed subgraph; use a subclass for the answer type.

    `subgraph` is built once per question and shared by every format, so only the
    serialization changes between conditions.
    """

    kind: ClassVar[QuestionKind]

    id: str
    text: str
    q_entities: tuple[str, ...]  # topic entities the question is about
    subgraph: tuple[Triple, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)  # benchmark-specific extras, e.g. num_hops
