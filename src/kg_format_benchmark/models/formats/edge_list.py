from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import relation_label
from kg_format_benchmark.models.types import Triple


class EdgeList(Format):
    """One `(subject, relation, object)` tuple per line, in the given order."""

    name = Condition.EDGE_LIST
    description = "an edge list of (subject, relation, object) triples"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write each triple as `(head, relation label, tail)` on its own line."""
        return "\n".join(f"({head}, {relation_label(relation)}, {tail})" for head, relation, tail in triples)
