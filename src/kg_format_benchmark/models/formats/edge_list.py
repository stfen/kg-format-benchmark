from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import relation_label, time_phrase
from kg_format_benchmark.models.types import Triple


class EdgeList(Format):
    """One `(subject, relation, object)` tuple per line, in the given order; temporal facts get a 4th element."""

    name = Condition.EDGE_LIST
    description = "an edge list of (subject, relation, object) triples"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write each triple as `(head, relation label, tail)` or `(head, relation label, tail, from 1876 to 1878)`."""
        return "\n".join(_line(triple) for triple in triples)


def _line(triple: Triple) -> str:
    """One edge-list line."""
    parts = [triple.head, relation_label(triple.relation), triple.tail]
    if triple.is_temporal:
        parts.append(time_phrase(triple))
    return f"({', '.join(parts)})"
