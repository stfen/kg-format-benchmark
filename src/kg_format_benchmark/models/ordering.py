"""Order of the facts in a subgraph, applied before serialization so every format sees the same order."""

import hashlib
import json
from collections.abc import Sequence
from enum import StrEnum

from kg_format_benchmark.models.formats.utils import relation_label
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


def order_triples(triples: Sequence[Triple], order: TripleOrder, seed: int, question_id: str) -> tuple[Triple, ...]:
    """The triples in the requested order.

    Grouping ranks subjects, then relations within a subject, by a hash of seed, question id and name, and
    keeps the variant's hash order inside a relation. The position of a group therefore does not depend on
    which other triples are shown, so triples shared by two noise levels or ablations keep their relative order.
    """
    if order is TripleOrder.AS_BUILT:
        return tuple(triples)
    return tuple(
        sorted(
            triples,
            key=lambda triple: (
                _rank(seed, question_id, triple.head),
                _rank(seed, question_id, triple.head, relation_label(triple.relation)),
                order_key(seed, question_id, triple),
            ),
        )
    )


def order_key(seed: int, question_id: str, triple: Triple) -> str:
    """Sort key of a triple in a variant: depends on the triple only, not on which other triples are shown."""
    text = json.dumps(triple.as_list(), ensure_ascii=False)
    return hashlib.sha256(f"{seed}|{question_id}|{text}".encode()).hexdigest()


def _rank(seed: int, question_id: str, *names: str) -> str:
    """A seeded hash of a subject (and relation), used as its sort key."""
    return hashlib.sha256("|".join([str(seed), question_id, *names]).encode()).hexdigest()
