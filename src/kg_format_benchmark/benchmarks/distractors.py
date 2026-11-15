"""Pad a question's evidence triples with distractors that cannot introduce another answer."""

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from kg_format_benchmark.models.types import Triple

MAX_TRIPLES = 40
FALLBACK_OVERSAMPLING = 5  # random pool candidates drawn per missing distractor, before filtering


def neighbour_index(triples: Iterable[Triple]) -> dict[str, set[Triple]]:
    """Map every entity to the set of triples it appears in, as head or as tail."""
    neighbours: defaultdict[str, set[Triple]] = defaultdict(set)
    for triple in triples:
        neighbours[triple.head].add(triple)
        neighbours[triple.tail].add(triple)
    return neighbours


def add_distractors(
    evidence: Iterable[Triple],
    pool: Sequence[Triple],
    neighbours: Mapping[str, set[Triple]],
    rng: random.Random,
    max_total: int = MAX_TRIPLES,
) -> list[Triple]:
    """Return the evidence plus distractors, up to `max_total` triples, shuffled.

    Distractors are sampled from triples touching an evidence entity first, then from the whole
    `pool`. A triple is never used as a distractor if it shares `(head, relation)` or
    `(relation, tail)` with an evidence triple, because it could then be a second valid answer.
    Duplicate evidence triples are dropped; evidence is never cut, even if it exceeds `max_total`.
    """
    unique_evidence = list(dict.fromkeys(evidence))
    evidence_set = set(unique_evidence)
    blocked_head_relation = {(triple.head, triple.relation) for triple in unique_evidence}
    blocked_relation_tail = {(triple.relation, triple.tail) for triple in unique_evidence}

    def is_safe(triple: Triple) -> bool:
        """Whether the triple is not evidence and cannot complete an evidence pattern differently."""
        return (
            triple not in evidence_set
            and (triple.head, triple.relation) not in blocked_head_relation
            and (triple.relation, triple.tail) not in blocked_relation_tail
        )

    entities = {entity for triple in unique_evidence for entity in (triple.head, triple.tail)}
    nearby = sorted({triple for entity in entities for triple in neighbours.get(entity, ()) if is_safe(triple)})
    missing = max(0, max_total - len(unique_evidence))
    distractors = rng.sample(nearby, min(missing, len(nearby)))
    if len(distractors) < missing:
        candidates = rng.sample(pool, min(len(pool), FALLBACK_OVERSAMPLING * missing))
        already_chosen = set(distractors)
        safe_candidates = [triple for triple in candidates if is_safe(triple) and triple not in already_chosen]
        distractors += safe_candidates[: missing - len(distractors)]
    subgraph = unique_evidence + distractors
    rng.shuffle(subgraph)
    return subgraph
