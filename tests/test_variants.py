from functools import cache
from itertools import pairwise
from pathlib import Path

import pytest

from kg_format_benchmark.benchmarks.distractors import POOL_SIZE, SafetyRule
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.models.questions import OpenQuestion, Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import (
    FILL_TO_40,
    Ablation,
    Variant,
    answer_in_context,
    canonical_noise,
    distractor_count,
    entities_of,
    materialize,
    touches,
)
from kg_format_benchmark.scoring.normalize import normalize

SLICES_DIR = Path(__file__).parent.parent / "data" / "slices"
OPEN_BENCHMARKS = ("BioStrat-QA", "HiddenPathQA", "ChronoQG")
SEEDS = (0, 1, 2)
RATIOS = ("r0", "r0.5", "r1", "r2", "r4", "r8")  # increasing noise

EVIDENCE = (
    Triple("Spy Hard", "directed by", "Rick Friedberg"),
    Triple("Rick Friedberg", "born in", "Los Angeles"),
    Triple("Los Angeles", "located in", "California"),
)
NEARBY = tuple(Triple("Spy Hard", f"relation {number}", f"Thing {number}") for number in range(6))
FAR = tuple(Triple(f"Film {number}", "has genre", "Comedy") for number in range(30))
QUESTION = OpenQuestion(
    id="q1",
    text="In which state was the director of Spy Hard born?",
    q_entities=("Spy Hard",),
    evidence=EVIDENCE,
    distractor_pool=NEARBY + FAR,
    answers=("California",),
)


@cache
def real_questions() -> tuple[Question, ...]:
    """Every question of the committed open-answer slices."""
    return tuple(question for name in OPEN_BENCHMARKS for question in read_slice(SLICES_DIR / f"{name}.jsonl"))


def variant(seed=0, noise=FILL_TO_40, ablation=Ablation.NONE):
    """A variant with the main-grid defaults."""
    return Variant(seed, noise, str(ablation))


def distractors(question, triples):
    """The triples that are not evidence of the question."""
    return [triple for triple in triples if triple not in question.evidence]


@pytest.mark.parametrize(
    ("seed", "noise", "ablation", "expected"),
    [
        (0, FILL_TO_40, "none", "s0"),
        (1, "r2", "none", "s1.n2"),
        (0, "r0", "none", "s0.n0"),
        (0, "r0.5", "none", "s0.n0.5"),
        (2, FILL_TO_40, "drop_answer_hop", "s2.a-drop_answer_hop"),
        (1, "r4", "drop_one_random", "s1.n4.a-drop_one_random"),
    ],
)
def test_variant_id(seed, noise, ablation, expected):
    assert Variant(seed, noise, ablation).id == expected


def test_noise_levels_are_canonical():
    assert canonical_noise("r2.0") == "r2"
    assert canonical_noise("r0.50") == "r0.5"
    assert canonical_noise(FILL_TO_40) == FILL_TO_40
    for wrong in ("2", "r", "r-1", "rnan", "rinf", "fill_to_30"):
        with pytest.raises(ValueError):
            canonical_noise(wrong)
    with pytest.raises(ValueError):
        Variant(0, "r2.0", "none")
    with pytest.raises(ValueError):
        Variant(0, FILL_TO_40, "drop_everything")
    with pytest.raises(ValueError):
        Variant(-1, FILL_TO_40, "none")


def test_distractor_count():
    assert distractor_count(FILL_TO_40, 3) == 37
    assert distractor_count(FILL_TO_40, 45) == 0
    assert distractor_count("r0.5", 3) == 2
    assert distractor_count("r2", 3) == 6


def test_fill_to_40_shows_evidence_and_nearby_first():
    triples = materialize(QUESTION, variant())
    assert set(EVIDENCE) | set(NEARBY) <= set(triples)
    assert len(triples) == len(EVIDENCE) + len(NEARBY) + len(FAR)  # the pool is smaller than 40


def test_ratio_takes_nearby_distractors_first():
    triples = materialize(QUESTION, variant(noise="r2"))
    assert set(distractors(QUESTION, triples)) == set(NEARBY)


def test_evidence_beyond_40_triples_is_kept():
    evidence = tuple(Triple(f"Entity {number}", "next", f"Entity {number + 1}") for number in range(45))
    question = OpenQuestion(id="long", text="?", q_entities=(), evidence=evidence, distractor_pool=FAR, answers=("x",))
    assert set(materialize(question, variant())) == set(evidence)


@pytest.mark.parametrize(
    ("ablation", "dropped"),
    [
        (Ablation.NONE, ()),
        (Ablation.DROP_ANSWER_HOP, (EVIDENCE[2],)),
        (Ablation.DROP_FIRST_HOP, (EVIDENCE[0],)),
        (Ablation.DROP_ALL_EVIDENCE, EVIDENCE),
    ],
)
def test_ablation_drops_the_specified_evidence(ablation, dropped):
    full = materialize(QUESTION, variant())
    ablated = materialize(QUESTION, variant(ablation=ablation))
    assert ablated == tuple(triple for triple in full if triple not in dropped)


def test_answer_hop_is_found_through_normalized_names():
    question = OpenQuestion(id="q2", text="?", q_entities=(), evidence=EVIDENCE, answers=("the california",))
    assert set(materialize(question, variant(ablation=Ablation.DROP_ANSWER_HOP))) == set(EVIDENCE[:2])


def test_drop_one_random_drops_one_seeded_evidence_triple():
    full = materialize(QUESTION, variant())
    dropped = [
        set(full) - set(materialize(QUESTION, variant(seed=seed, ablation=Ablation.DROP_ONE_RANDOM))) for seed in range(20)
    ]
    assert all(len(triples) == 1 and triples <= set(EVIDENCE) for triples in dropped)
    assert len({triple for triples in dropped for triple in triples}) > 1


def test_answer_in_context():
    assert answer_in_context(EVIDENCE, ["California"])
    assert answer_in_context(EVIDENCE, ["Golden State", "california"])  # an alias, normalized
    assert not answer_in_context(EVIDENCE[:2], ["California"])
    assert not answer_in_context(EVIDENCE, ["Calif"])


def test_every_pool_triple_is_safe_and_unique():
    for question in real_questions():
        rule = SafetyRule.of(question.evidence)
        assert all(rule.allows(triple) for triple in question.distractor_pool), question.id
        assert len(set(question.distractor_pool)) == len(question.distractor_pool) <= POOL_SIZE
        assert len(set(question.evidence)) == len(question.evidence) > 0


def test_pools_list_nearby_candidates_first():
    for question in real_questions():
        entities = entities_of(question.evidence)
        near = [touches(triple, entities) for triple in question.distractor_pool]
        assert near == sorted(near, reverse=True), question.id


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_levels_are_nested_and_keep_their_order(seed):
    for question in real_questions():
        levels = [materialize(question, variant(seed, noise)) for noise in RATIOS]
        for smaller, larger in pairwise(levels):
            assert set(smaller) <= set(larger), question.id
            assert tuple(triple for triple in larger if triple in set(smaller)) == smaller, question.id
        for level in (*levels, materialize(question, variant(seed))):
            assert set(question.evidence) <= set(level)


@pytest.mark.parametrize("seed", SEEDS)
def test_ablations_only_remove_evidence_and_keep_the_order(seed):
    for question in real_questions():
        full = materialize(question, variant(seed))
        for ablation in Ablation:
            ablated = materialize(question, variant(seed, ablation=ablation))
            removed = set(full) - set(ablated)
            assert set(ablated) <= set(full) and removed <= set(question.evidence), (question.id, ablation)
            assert tuple(triple for triple in full if triple not in removed) == ablated, (question.id, ablation)
            assert removed == _expected_removed(question, ablation) or ablation is Ablation.DROP_ONE_RANDOM
            if ablation is Ablation.DROP_ONE_RANDOM:
                assert len(removed) == 1


def _expected_removed(question: Question, ablation: Ablation) -> set[Triple]:
    """The evidence triples an ablation should remove, computed independently of `models.variants`."""
    answers = {normalize(name) for name in question.answer_names}
    topics = {normalize(name) for name in question.q_entities}
    evidence = set(question.evidence)
    match ablation:
        case Ablation.NONE:
            return set()
        case Ablation.DROP_ANSWER_HOP:
            return {triple for triple in evidence if {normalize(triple.head), normalize(triple.tail)} & answers}
        case Ablation.DROP_FIRST_HOP:
            return {triple for triple in evidence if {normalize(triple.head), normalize(triple.tail)} & topics}
        case Ablation.DROP_ALL_EVIDENCE:
            return evidence
        case Ablation.DROP_ONE_RANDOM:
            return set()


def test_materialize_is_deterministic():
    reread = {question.id: question for name in OPEN_BENCHMARKS for question in read_slice(SLICES_DIR / f"{name}.jsonl")}
    for question in real_questions():
        for noise in (FILL_TO_40, "r2"):
            chosen = variant(1, noise, Ablation.DROP_ONE_RANDOM)
            assert materialize(question, chosen) == materialize(reread[question.id], chosen)


def test_different_seeds_give_different_distractors_on_real_slices():
    for question in real_questions():
        count = distractor_count(FILL_TO_40, len(question.evidence))
        nearby = sum(touches(triple, entities_of(question.evidence)) for triple in question.distractor_pool)
        if nearby == count or len(question.distractor_pool) <= count:
            continue  # the seeds can only reorder the same distractors
        chosen = [set(distractors(question, materialize(question, variant(seed)))) for seed in SEEDS]
        assert chosen[0] != chosen[1] and chosen[1] != chosen[2] and chosen[0] != chosen[2], question.id


def test_different_seeds_give_different_orders():
    question = next(question for question in real_questions() if len(question.evidence) >= 8)
    orders = {materialize(question, variant(seed, "r0")) for seed in SEEDS}
    assert len(orders) == len(SEEDS)


def test_the_gold_answer_is_in_every_full_subgraph():
    for question in real_questions():
        assert answer_in_context(materialize(question, variant()), question.answer_names), question.id
