"""Subgraph variants: the triples a prompt shows for a question, given a seed, a noise level and an ablation.

A slice stores each question's evidence and distractor pool once. `materialize` turns them into the
triples of one variant; it is pure and deterministic, so every format, model and condition of a variant
reads exactly the same triples.
"""

import hashlib
import json
import math
import random
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.scoring.normalize import normalize

FILL_TO_40 = "fill_to_40"
FILL_TARGET = 40  # triples per subgraph at `fill_to_40`, evidence included
RATIO_PREFIX = "r"
LEGACY_VARIANT_ID = "v1"  # predictions from before phase 3: the one fixed subgraph of a schema-1 slice


class Ablation(StrEnum):
    """Which evidence triples a variant leaves out; the distractors stay those of its noise level."""

    NONE = "none"
    DROP_ANSWER_HOP = "drop_answer_hop"  # evidence triples that name a gold answer
    DROP_FIRST_HOP = "drop_first_hop"  # evidence triples that name a topic entity
    DROP_ONE_RANDOM = "drop_one_random"  # one evidence triple, chosen with the variant's seed
    DROP_ALL_EVIDENCE = "drop_all_evidence"  # only distractors remain (unlike `no_kg`, which shows no facts)


@dataclass(frozen=True)
class Variant:
    """One way to build a question's subgraph: distractor seed, noise level and ablation.

    `noise` is `fill_to_40` (distractors until the subgraph has 40 triples) or `r{ratio}`
    (`round(ratio * |evidence|)` distractors), written in canonical form (`r0.5`, `r2`).
    """

    seed: int
    noise: str
    ablation: str

    def __post_init__(self) -> None:
        """Reject a negative seed, an unknown ablation and a noise level that is not in canonical form."""
        if self.seed < 0:
            raise ValueError(f"subgraph seed {self.seed} must not be negative")
        Ablation(self.ablation)
        if canonical_noise(self.noise) != self.noise:
            raise ValueError(f"noise {self.noise!r} must be written as {canonical_noise(self.noise)!r}")

    @property
    def id(self) -> str:
        """Short stable name, e.g. `s0`, `s1.n2` (noise r2), `s0.n0.5`, `s2.a-drop_answer_hop`."""
        noise = "" if self.noise == FILL_TO_40 else f".n{self.noise.removeprefix(RATIO_PREFIX)}"
        ablation = "" if self.ablation == Ablation.NONE else f".a-{self.ablation}"
        return f"s{self.seed}{noise}{ablation}"


def canonical_noise(noise: str) -> str:
    """The canonical spelling of a noise level (`r2.0` -> `r2`); raises `ValueError` for anything else."""
    if noise == FILL_TO_40:
        return noise
    try:
        ratio = float(noise.removeprefix(RATIO_PREFIX)) if noise.startswith(RATIO_PREFIX) else math.nan
    except ValueError:
        ratio = math.nan
    if not (math.isfinite(ratio) and ratio >= 0):
        raise ValueError(f"unknown noise level {noise!r}: use {FILL_TO_40} or r<ratio ≥ 0>, e.g. r0.5")
    return f"{RATIO_PREFIX}{ratio:g}"


def distractor_count(noise: str, evidence_size: int) -> int:
    """How many distractors a noise level asks for, given the number of evidence triples."""
    if noise == FILL_TO_40:
        return max(0, FILL_TARGET - evidence_size)
    return round(float(noise.removeprefix(RATIO_PREFIX)) * evidence_size)


def materialize(question: Question, variant: Variant) -> tuple[Triple, ...]:
    """The triples one variant of a question shows, in the variant's order.

    Distractors are taken from the top of the seeded ranking of the pool, so a higher noise level only
    adds triples; then the ablation removes evidence triples; then all triples are sorted by a hash of
    seed, question id and triple, so their relative order is the same at every noise level and ablation.
    Evidence is never cut and distractors never make room for it.
    """
    count = distractor_count(variant.noise, len(question.evidence))
    distractors = ranked_distractors(question, variant.seed)[:count]
    triples = [*kept_evidence(question, variant), *distractors]
    return tuple(sorted(triples, key=lambda triple: order_key(variant.seed, question.id, triple)))


def ranked_distractors(question: Question, seed: int) -> list[Triple]:
    """The distractor pool in seeded order: nearby triples (touching an evidence entity) first, then the others."""
    entities = entities_of(question.evidence)
    nearby = [triple for triple in question.distractor_pool if touches(triple, entities)]
    fallback = [triple for triple in question.distractor_pool if not touches(triple, entities)]
    rng = random.Random(f"{question.id}|{seed}")
    rng.shuffle(nearby)
    rng.shuffle(fallback)
    return nearby + fallback


def kept_evidence(question: Question, variant: Variant) -> tuple[Triple, ...]:
    """The evidence triples the variant's ablation leaves in."""
    evidence = question.evidence
    match Ablation(variant.ablation):
        case Ablation.NONE:
            return evidence
        case Ablation.DROP_ANSWER_HOP:
            answers = name_forms(question.answer_names)
            return tuple(triple for triple in evidence if not names_any(triple, answers))
        case Ablation.DROP_FIRST_HOP:
            topics = name_forms(question.q_entities)
            return tuple(triple for triple in evidence if not names_any(triple, topics))
        case Ablation.DROP_ONE_RANDOM:
            if not evidence:
                return evidence
            dropped = random.Random(f"{question.id}|{variant.seed}|{variant.ablation}").randrange(len(evidence))
            return evidence[:dropped] + evidence[dropped + 1 :]
        case Ablation.DROP_ALL_EVIDENCE:
            return ()


def order_key(seed: int, question_id: str, triple: Triple) -> str:
    """Sort key of a triple in a variant: depends on the triple only, not on which other triples are shown."""
    text = json.dumps(triple.as_list(), ensure_ascii=False)
    return hashlib.sha256(f"{seed}|{question_id}|{text}".encode()).hexdigest()


def subgraph_sha256(triples: Sequence[Triple]) -> str:
    """Checksum of the materialized triples in their order, to compare subgraphs across runs."""
    text = json.dumps([triple.as_list() for triple in triples], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def entities_of(triples: Iterable[Triple]) -> set[str]:
    """Every head and tail of the triples."""
    return {entity for triple in triples for entity in (triple.head, triple.tail)}


def touches(triple: Triple, entities: Collection[str]) -> bool:
    """Whether the triple's head or tail is one of the entities."""
    return triple.head in entities or triple.tail in entities


def name_forms(names: Iterable[str]) -> set[str]:
    """The names normalized as the scorer compares them, without empty forms."""
    return {normalize(name) for name in names} - {""}


def names_any(triple: Triple, forms: Collection[str]) -> bool:
    """Whether the triple's head or tail is one of the normalized names in `forms` (see `name_forms`)."""
    return normalize(triple.head) in forms or normalize(triple.tail) in forms


def answer_in_context(triples: Iterable[Triple], names: Iterable[str]) -> bool:
    """Whether a gold answer (or one of its aliases, if given in `names`) is a head or tail of the triples."""
    forms = name_forms(names)
    return any(names_any(triple, forms) for triple in triples)


def evidence_count(question: Question, triples: Iterable[Triple]) -> int:
    """How many of the triples are evidence of the question (the rest are distractors)."""
    evidence = set(question.evidence)
    return sum(triple in evidence for triple in triples)
