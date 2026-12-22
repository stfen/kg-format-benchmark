"""ChronoQG: temporal multi-hop questions over CronKG (Wikidata) and EventKG (arXiv 2607.14770).

Released for question generation; each record holds a support subgraph of temporal facts, the
unique answer entity and a verified natural-language question, so it is used here as open-answer QA.
"""

import random
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from kg_format_benchmark.benchmarks.distractors import distractor_pool, neighbour_index, question_rng
from kg_format_benchmark.benchmarks.jsonl import read_jsonl
from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName, rows_by_id
from kg_format_benchmark.models.questions import OpenQuestion, QuestionKind
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import FILL_TARGET

REPO_URL = "https://anonymous.4open.science/api/repo/ChronoQG-AB85/file/data"  # anonymous review snapshot
SPLITS = {"Cron-S": "cronkg-s", "Cron-M": "cronkg-m", "Event-S": "eventkg-s", "Event-M": "eventkg-m"}
SOURCES = ("Cron", "Event")  # split name prefix of each source KG
UNLABELLED_ENTITY = re.compile(r"[QE]\d+")  # bare Wikidata / EventKG ids


class ChronoQG(Benchmark):
    """Verified questions, equally many from each split (CronKG / EventKG x single / multiple constraints).

    Evidence is the record's support subgraph: every candidate fact the question's temporal constraints
    choose between, with its validity years. Only questions whose support subgraph fits the 40-triple cap
    and has no unlabelled entity ids are used. Distractor candidates are facts of other questions from the
    same source KG.
    """

    name = BenchmarkName.CHRONOQG
    files = {f"chronoqg/{file_name}.jsonl": f"{REPO_URL}/{file_name}.jsonl" for file_name in SPLITS.values()}
    released = date(2026, 7, 1)  # arXiv 2607.14770
    question_kind = QuestionKind.OPEN

    def build_slice(
        self, raw_dir: Path, num_questions: int, question_seed: int, question_ids: Sequence[str] | None = None
    ) -> list[OpenQuestion]:
        """Sample usable questions per split and give each its support facts and distractor pool."""
        rows = {split: read_jsonl(raw_dir / f"chronoqg/{file_name}.jsonl") for split, file_name in SPLITS.items()}
        pools = {source: _pool(rows, source) for source in SOURCES}
        neighbours = {source: neighbour_index(pool) for source, pool in pools.items()}
        if question_ids is None:
            picked = _sample(rows, num_questions, random.Random(question_seed))
        else:
            every_row = [(split, row) for split, split_rows in rows.items() for row in split_rows]
            picked = rows_by_id(every_row, question_ids, lambda split_row: slice_question_id(*split_row))
        return [_question(split, row, pools[_source(split)], neighbours[_source(split)], question_seed) for split, row in picked]


def _sample(
    rows: Mapping[str, Sequence[Mapping[str, Any]]], num_questions: int, rng: random.Random
) -> list[tuple[str, Mapping[str, Any]]]:
    """Equally many random usable records per split, as `(split, record)` pairs."""
    picked: list[tuple[str, Mapping[str, Any]]] = []
    for split, count in zip(rows, _split_counts(num_questions, len(rows)), strict=True):
        usable = [row for row in rows[split] if is_usable(row)]
        picked += [(split, row) for row in rng.sample(usable, min(count, len(usable)))]
    return picked


def support_facts(row: Mapping[str, Any]) -> list[Triple]:
    """The record's subgraph as temporal triples (years as text), duplicates removed."""
    return list(
        dict.fromkeys(
            Triple(fact["subject"], fact["relation"], fact["object"], str(fact["start"]), str(fact["end"]))
            for fact in row["subgraph"]
        )
    )


def has_unlabelled_entity(facts: Iterable[Triple]) -> bool:
    """Whether any fact names an entity only by its bare id (e.g. 'E20940127')."""
    return any(UNLABELLED_ENTITY.fullmatch(entity) for fact in facts for entity in (fact.head, fact.tail))


def is_usable(row: Mapping[str, Any]) -> bool:
    """Verified, fits the triple cap, every entity has a label, and the answer is in the subgraph."""
    facts = support_facts(row)
    entities = {entity for fact in facts for entity in (fact.head, fact.tail)}
    return (
        row["metadata"].get("verified_pass") is True
        and len(facts) <= FILL_TARGET
        and not has_unlabelled_entity(facts)
        and row["answer"] in entities
    )


def question_entities(text: str, facts: Sequence[Triple], answer: str) -> tuple[str, ...]:
    """Subgraph entities named in the question text (case-insensitive), in first-seen order, without the answer."""
    lowered = text.lower()
    entities = dict.fromkeys(entity for fact in facts for entity in (fact.head, fact.tail))
    return tuple(entity for entity in entities if entity != answer and entity.lower() in lowered)


def _source(split: str) -> str:
    """The source KG of a split: 'Cron-M' -> 'Cron'."""
    return split.split("-")[0]


def _pool(rows: Mapping[str, Sequence[Mapping[str, Any]]], source: str) -> list[Triple]:
    """Every labelled support fact of every record from one source KG, as distractor candidates."""
    facts = {
        fact
        for split, split_rows in rows.items()
        if _source(split) == source
        for row in split_rows
        for fact in support_facts(row)
        if not has_unlabelled_entity([fact])
    }
    return sorted(facts)


def _split_counts(num_questions: int, num_splits: int) -> list[int]:
    """Questions per split: equal shares, the remainder to the first splits."""
    share, remainder = divmod(num_questions, num_splits)
    return [share + (index < remainder) for index in range(num_splits)]


def slice_question_id(split: str, row: Mapping[str, Any]) -> str:
    """The slice's id of a record of a split."""
    return f"chronoqg-{split.lower()}-{row['id']}"


def _question(
    split: str,
    row: Mapping[str, Any],
    pool: Sequence[Triple],
    neighbours: Mapping[str, set[Triple]],
    question_seed: int,
) -> OpenQuestion:
    """Turn one record into a question."""
    question_id = slice_question_id(split, row)
    evidence = support_facts(row)
    metadata = row["metadata"]
    return OpenQuestion(
        id=question_id,
        text=row["final_question"],
        q_entities=question_entities(row["final_question"], evidence, row["answer"]),
        evidence=tuple(evidence),
        distractor_pool=distractor_pool(evidence, pool, neighbours, question_rng(question_seed, question_id)),
        answers=(row["answer"],),
        meta={
            "split": split,
            "source_kg": metadata["source_kg"],
            "num_hops": row["hop_count"],
            "graph_structure": row["graph_structure"],
            "temporal_constraint_count": row["temporal_constraint_count"],
            "temporal_constraints": [constraint["code"] for constraint in row["temporal_constraints"]],
            "template_id": metadata["template_id"],
            "support_facts": len(evidence),
        },
    )
