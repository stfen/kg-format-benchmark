import random

from kg_format_benchmark.benchmarks.distractors import (
    SafetyRule,
    distractor_pool,
    neighbour_index,
    question_rng,
    unique_evidence,
)
from kg_format_benchmark.models.types import Triple

EVIDENCE = (Triple("Spy Hard", "directed by", "Rick Friedberg"),)
NEARBY = [
    Triple("Spy Hard", "release year", "1996"),
    Triple("Rick Friedberg", "born in", "Chicago"),
]
UNSAFE = [
    Triple("Spy Hard", "directed by", "Someone Else"),  # same (head, relation): a second answer
    Triple("Other Film", "directed by", "Rick Friedberg"),  # same (relation, tail)
]
FAR = [Triple(f"Film {number}", "has genre", "Comedy") for number in range(10)]
POOL = sorted(set(EVIDENCE) | set(NEARBY + UNSAFE + FAR))


def build(size, seed=0, evidence=EVIDENCE):
    """The distractor pool of `evidence` drawn from `POOL`."""
    return distractor_pool(evidence, POOL, neighbour_index(POOL), random.Random(seed), size=size)


def test_neighbour_index_uses_head_and_tail():
    index = neighbour_index([*EVIDENCE, *NEARBY])
    assert index["Rick Friedberg"] == {EVIDENCE[0], NEARBY[1]}
    assert index["1996"] == {NEARBY[0]}


def test_safety_rule_blocks_evidence_and_alternative_answers():
    rule = SafetyRule.of(EVIDENCE)
    assert not any(rule.allows(triple) for triple in [*EVIDENCE, *UNSAFE])
    assert all(rule.allows(triple) for triple in NEARBY + FAR)


def test_pool_never_holds_evidence_or_unsafe_triples():
    assert not set(build(size=len(POOL))) & set(EVIDENCE + tuple(UNSAFE))


def test_nearby_triples_come_first_then_the_fallback():
    pool = build(size=6)
    assert len(pool) == len(set(pool)) == 6
    assert pool[:2] == tuple(sorted(NEARBY))
    assert set(pool[2:]) <= set(FAR)


def test_only_a_sample_of_nearby_triples_when_there_are_more_than_the_size():
    assert set(build(size=1)) <= set(NEARBY) and len(build(size=1)) == 1


def test_unique_evidence_keeps_the_source_order():
    assert unique_evidence([NEARBY[1], *EVIDENCE, NEARBY[1]]) == (NEARBY[1], EVIDENCE[0])


def test_same_seed_same_pool():
    assert build(size=8, seed=3) == build(size=8, seed=3)
    assert build(size=8, seed=3) != build(size=8, seed=4)


def test_question_rng_depends_on_seed_and_question_only():
    assert question_rng(0, "q1").random() == question_rng(0, "q1").random()
    assert question_rng(0, "q1").random() != question_rng(0, "q2").random()
    assert question_rng(0, "q1").random() != question_rng(1, "q1").random()
