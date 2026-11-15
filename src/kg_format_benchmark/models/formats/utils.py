"""Helpers shared between serialization formats."""

from collections import defaultdict
from collections.abc import Sequence

from kg_format_benchmark.models.types import Triple


def relation_label(relation: str) -> str:
    """Turn a raw relation id into readable words.

    Keeps only the last dot-separated segment and replaces underscores with spaces, e.g.
    'people.person.place_of_birth' -> 'place of birth', 'directed_by' -> 'directed by'.
    """
    return relation.split(".")[-1].replace("_", " ")


def group_by_subject(triples: Sequence[Triple]) -> dict[str, dict[str, list[str]]]:
    """Group triples as head -> relation label -> list of tails.

    Heads and relations keep their first-seen order, so facts about the same subject end up
    next to each other (note: this reorders facts compared to the input list).
    """
    grouped: defaultdict[str, defaultdict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for head, relation, tail in triples:
        grouped[head][relation_label(relation)].append(tail)
    return {head: dict(relations) for head, relations in grouped.items()}
