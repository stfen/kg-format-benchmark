import random

from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.benchmarks.distractors import add_distractors, neighbour_index

EVIDENCE = [Triple("Spy Hard", "directed by", "Rick Friedberg")]
NEARBY = [
    Triple("Spy Hard", "release year", "1996"),
    Triple("Rick Friedberg", "born in", "Chicago"),
]
UNSAFE = [
    Triple("Spy Hard", "directed by", "Someone Else"),  # same (head, relation): a second answer
    Triple("Other Film", "directed by", "Rick Friedberg"),  # same (relation, tail)
]
FAR = [Triple(f"Film {number}", "has genre", "Comedy") for number in range(10)]
POOL = sorted(set(EVIDENCE + NEARBY + UNSAFE + FAR))


def build(max_total, seed=0, evidence=EVIDENCE):
    return add_distractors(evidence, POOL, neighbour_index(POOL), random.Random(seed), max_total=max_total)


def test_neighbour_index_uses_head_and_tail():
    index = neighbour_index(EVIDENCE + NEARBY)
    assert index["Rick Friedberg"] == {EVIDENCE[0], NEARBY[1]}
    assert index["1996"] == {NEARBY[0]}


def test_evidence_always_kept():
    assert set(EVIDENCE) <= set(build(max_total=5))


def test_unsafe_triples_never_added():
    assert not set(UNSAFE) & set(build(max_total=len(POOL)))


def test_nearby_triples_come_before_random_ones():
    assert set(build(max_total=3)) == set(EVIDENCE + NEARBY)


def test_falls_back_to_pool_when_neighbours_run_out():
    subgraph = build(max_total=6)
    assert len(subgraph) == 6
    assert set(EVIDENCE + NEARBY) <= set(subgraph)
    assert len(set(subgraph)) == 6


def test_duplicate_evidence_is_dropped():
    assert build(max_total=1, evidence=EVIDENCE * 3) == EVIDENCE


def test_evidence_is_not_cut_by_the_cap():
    evidence = NEARBY + EVIDENCE
    assert set(build(max_total=1, evidence=evidence)) == set(evidence)


def test_same_seed_same_subgraph():
    assert build(max_total=8, seed=3) == build(max_total=8, seed=3)
    assert build(max_total=8, seed=3) != build(max_total=8, seed=4)
