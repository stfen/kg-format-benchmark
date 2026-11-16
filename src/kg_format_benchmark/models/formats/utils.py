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


def time_phrase(triple: Triple) -> str:
    """When a temporal fact holds, in words: 'in 1990', 'from 1876 to 1878', 'since 1990', 'until 1990'; '' if timeless."""
    if triple.start is not None and triple.start == triple.end:
        return f"in {triple.start}"
    if triple.start is not None and triple.end is not None:
        return f"from {triple.start} to {triple.end}"
    if triple.start is not None:
        return f"since {triple.start}"
    if triple.end is not None:
        return f"until {triple.end}"
    return ""


def time_fields(triple: Triple) -> dict[str, str]:
    """When a temporal fact holds, as named fields: {'time': t} for a point, {'start': s, 'end': e} otherwise."""
    if triple.start is not None and triple.start == triple.end:
        return {"time": triple.start}
    return {key: value for key, value in (("start", triple.start), ("end", triple.end)) if value is not None}


def group_by_subject(triples: Sequence[Triple]) -> dict[str, dict[str, list[Triple]]]:
    """Group triples as head -> relation label -> list of triples (the tails, with their times).

    Heads and relations keep their first-seen order, so facts about the same subject end up
    next to each other (note: this reorders facts compared to the input list).
    """
    grouped: defaultdict[str, defaultdict[str, list[Triple]]] = defaultdict(lambda: defaultdict(list))
    for triple in triples:
        grouped[triple.head][relation_label(triple.relation)].append(triple)
    return {head: dict(relations) for head, relations in grouped.items()}
