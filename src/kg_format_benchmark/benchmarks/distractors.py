"""Build a question's distractor pool: candidates that cannot introduce another answer, nearby ones first."""

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import entities_of

POOL_SIZE = 200  # candidates stored per question; enough for r4 on evidence of up to 50 triples
FALLBACK_OVERSAMPLING = 5  # random pool candidates drawn per missing candidate, before filtering


@dataclass(frozen=True)
class SafetyRule:
    """Which triples may be distractors of some evidence.

    A triple is never a distractor if it is evidence, or shares `(head, relation)` or `(relation, tail)`
    with an evidence triple, because it could then be a second valid answer.
    """

    evidence: frozenset[Triple]
    head_relations: frozenset[tuple[str, str]]
    relation_tails: frozenset[tuple[str, str]]

    @classmethod
    def of(cls, evidence: Iterable[Triple]) -> Self:
        """The rule for one question's evidence."""
        evidence = frozenset(evidence)
        return cls(
            evidence=evidence,
            head_relations=frozenset((triple.head, triple.relation) for triple in evidence),
            relation_tails=frozenset((triple.relation, triple.tail) for triple in evidence),
        )

    def allows(self, triple: Triple) -> bool:
        """Whether the triple is not evidence and cannot complete an evidence pattern differently."""
        return (
            triple not in self.evidence
            and (triple.head, triple.relation) not in self.head_relations
            and (triple.relation, triple.tail) not in self.relation_tails
        )


def neighbour_index(triples: Iterable[Triple]) -> dict[str, set[Triple]]:
    """Map every entity to the set of triples it appears in, as head or as tail."""
    neighbours: defaultdict[str, set[Triple]] = defaultdict(set)
    for triple in triples:
        neighbours[triple.head].add(triple)
        neighbours[triple.tail].add(triple)
    return neighbours


def unique_evidence(triples: Iterable[Triple]) -> tuple[Triple, ...]:
    """The evidence triples without duplicates, in their source order."""
    return tuple(dict.fromkeys(triples))


def question_rng(question_seed: int, question_id: str) -> random.Random:
    """The random generator of one question's own draws (its distractor pool), independent of other questions."""
    return random.Random(f"{question_seed}|{question_id}")


def distractor_pool(
    evidence: Sequence[Triple],
    pool: Sequence[Triple],
    neighbours: Mapping[str, set[Triple]],
    rng: random.Random,
    size: int = POOL_SIZE,
) -> tuple[Triple, ...]:
    """Up to `size` safe distractor candidates: nearby triples first, then a fallback sample of `pool`, each part sorted.

    Nearby triples touch an evidence entity (looked up in `neighbours`, built from `pool`); a random
    `size` of them is kept if there are more. The fallback fills the rest with random safe triples of `pool`.
    """
    rule = SafetyRule.of(evidence)
    nearby = sorted({triple for entity in entities_of(evidence) for triple in neighbours.get(entity, ()) if rule.allows(triple)})
    if len(nearby) >= size:
        return tuple(sorted(rng.sample(nearby, size)))
    missing = size - len(nearby)
    candidates = rng.sample(pool, min(len(pool), FALLBACK_OVERSAMPLING * missing))
    taken = set(nearby)
    fallback = [triple for triple in dict.fromkeys(candidates) if rule.allows(triple) and triple not in taken]
    return (*nearby, *sorted(fallback[:missing]))
