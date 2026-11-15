"""Fields shared by every kind of benchmark question."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from kg_format_benchmark.models.types import Triple


@dataclass(frozen=True, kw_only=True)
class Question:
    """One benchmark question with its fixed subgraph; use a subclass for the answer type.

    `subgraph` is built once per question and shared by every format, so only the
    serialization changes between conditions.
    """

    id: str
    text: str
    q_entities: tuple[str, ...]  # topic entities the question is about
    subgraph: tuple[Triple, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)  # benchmark-specific extras, e.g. num_hops
