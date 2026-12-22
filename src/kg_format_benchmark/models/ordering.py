"""Order of the facts in a subgraph, applied before serialization so every format sees the same order."""

from collections.abc import Sequence
from enum import StrEnum

from kg_format_benchmark.models.formats.utils import group_by_subject
from kg_format_benchmark.models.types import Triple


class TripleOrder(StrEnum):
    """How a subgraph's triples are ordered before any format renders them.

    `AS_BUILT` keeps the order of the subgraph variant (`models.variants.materialize`: a seeded hash
    order). JSON and Turtle group facts by subject anyway,
    so under `AS_BUILT` they differ from the line-based formats in order as well as in syntax.
    `GROUPED_BY_SUBJECT` gives every format the grouped order, which removes that confound.
    """

    AS_BUILT = "as_built"
    GROUPED_BY_SUBJECT = "grouped_by_subject"


def order_triples(triples: Sequence[Triple], order: TripleOrder) -> tuple[Triple, ...]:
    """The triples in the requested order; grouping follows the first-seen order of subjects and relations."""
    if order is TripleOrder.AS_BUILT:
        return tuple(triples)
    grouped = group_by_subject(triples).values()
    return tuple(triple for relations in grouped for facts in relations.values() for triple in facts)
