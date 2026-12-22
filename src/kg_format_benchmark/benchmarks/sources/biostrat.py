"""BioStrat-QA: biomedical questions over PrimeKG, stratified by 1/2/3 hops (AdaPath, arXiv 2608.30556)."""

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from kg_format_benchmark.benchmarks.distractors import distractor_pool, neighbour_index, question_rng, unique_evidence
from kg_format_benchmark.benchmarks.jsonl import read_jsonl
from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName, rows_by_id
from kg_format_benchmark.models.questions import OpenQuestion, QuestionKind
from kg_format_benchmark.models.types import Triple

HF_URL = "https://huggingface.co/datasets/kjh-0906/biostrat-qa/resolve/main"
SPLITS = ("train", "dev", "test")


class BioStratQA(Benchmark):
    """Test-split questions (`implicit_query`), equally many per hop count.

    Evidence is the benchmark's reference path; distractor candidates come from the triples of all splits.
    """

    name = BenchmarkName.BIOSTRAT_QA
    files = {f"biostrat/{split}.jsonl": f"{HF_URL}/{split}.jsonl" for split in SPLITS}
    released = date(2026, 8, 1)  # arXiv 2608.30556
    question_kind = QuestionKind.OPEN

    def build_slice(
        self, raw_dir: Path, num_questions: int, question_seed: int, question_ids: Sequence[str] | None = None
    ) -> list[OpenQuestion]:
        """Sample test questions per hop count and give each its reference triples and distractor pool."""
        rows = {split: read_jsonl(raw_dir / f"biostrat/{split}.jsonl") for split in SPLITS}
        pool = sorted({Triple(*triple) for split_rows in rows.values() for row in split_rows for triple in row["triplets"]})
        neighbours = neighbour_index(pool)
        if question_ids is None:
            picked = _stratify_by_hops(rows["test"], num_questions, random.Random(question_seed))
        else:
            picked = rows_by_id(rows["test"], question_ids, _question_id)
        return [_question(row, pool, neighbours, question_seed) for row in picked]


def _stratify_by_hops(rows: Sequence[dict[str, Any]], num_questions: int, rng: random.Random) -> list[dict[str, Any]]:
    """Pick about `num_questions / number of hop counts` shuffled rows per hop count.

    The remainder goes to the lowest hop counts, whatever their numbering.
    """
    rows_by_hops: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_hops[row["num_hops"]].append(row)
    per_hop_count, remainder = divmod(num_questions, len(rows_by_hops))
    picked: list[dict[str, Any]] = []
    for rank, hops in enumerate(sorted(rows_by_hops)):
        rng.shuffle(rows_by_hops[hops])
        picked += rows_by_hops[hops][: per_hop_count + (rank < remainder)]
    return picked


def _question_id(row: dict[str, Any]) -> str:
    """The slice's id of a test row."""
    return f"biostrat-test-{row['data_id']}"


def _question(
    row: dict[str, Any], pool: Sequence[Triple], neighbours: Mapping[str, set[Triple]], question_seed: int
) -> OpenQuestion:
    """Turn one raw row into a question; every valid answer id's name is accepted as gold."""
    names = {node["id"]: node["name"] for node in row["node_metadata"]}
    answers = {names[node_id] for node_id in row["valid_answer_ids"] if node_id in names} | {row["answer_entity"]["name"]}
    question_id = _question_id(row)
    evidence = unique_evidence(Triple(*triple) for triple in row["triplets"])
    return OpenQuestion(
        id=question_id,
        text=row["implicit_query"],
        q_entities=tuple(row["topic_entities"].values()),
        evidence=evidence,
        distractor_pool=distractor_pool(evidence, pool, neighbours, question_rng(question_seed, question_id)),
        answers=tuple(sorted(answers)),
        meta={"num_hops": row["num_hops"], "template_id": row["template_id"]},
    )
