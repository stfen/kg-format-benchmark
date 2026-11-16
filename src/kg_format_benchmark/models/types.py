"""Core data types shared by every stage."""

from typing import NamedTuple


class Triple(NamedTuple):
    """One KG fact `(head, relation, tail)`, optionally valid only from `start` to `end`.

    `start` / `end` are time points as text (e.g. years, '1876'); both are None for timeless facts,
    and equal for facts that hold at one point in time. Formats render the time only when present.
    """

    head: str
    relation: str
    tail: str
    start: str | None = None
    end: str | None = None

    @property
    def is_temporal(self) -> bool:
        """Whether the fact carries a validity time."""
        return self.start is not None or self.end is not None
