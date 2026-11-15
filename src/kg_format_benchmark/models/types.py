"""Core data types shared by every stage."""

from typing import NamedTuple


class Triple(NamedTuple):
    """One KG fact `(head, relation, tail)`; unpacks like a plain tuple."""

    head: str
    relation: str
    tail: str
