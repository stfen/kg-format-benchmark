"""HiddenPathQA: multi-domain Wikidata questions over 2-6 hop paths (NeurIPS 2026 D&B, arXiv 2611.11802)."""

import json
import random
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

from kg_format_benchmark.models.questions import MultipleChoiceQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName
from kg_format_benchmark.benchmarks.distractors import add_distractors, neighbour_index
from kg_format_benchmark.benchmarks.jsonl import read_jsonl

HF_URL = "https://huggingface.co/datasets/suminJo/HiddenPathQA/resolve/main"
OPTION_KEYS = "abcde"
PATH_STEP = re.compile(r"\s*-->\s*\(\s*(.+?)\s*\)\s*-->\s*")  # 'A --> (relation) --> B'
QUESTION_ID = re.compile(r'\{"question_id":\s*(\d+)')
WIKIDATA_ID = re.compile(r"Q\d+")
META_RELATIONS = frozenset({
    "topic's main category",
    "category's main topic",
    "described by source",
    "on focus list of wikimedia project",
    "said to be the same as",
    "different from",
    "topic has template",
    "maintained by wikiproject",
})


class HiddenPathQA(Benchmark):
    """Random questions, 5-option multiple choice.

    Evidence is the gold path; distractors come from the question's released candidate paths,
    without Wikimedia bookkeeping relations, category/template pages and unlabelled ids.
    """

    name = BenchmarkName.HIDDEN_PATH_QA
    files = {f"hiddenpathqa/{file_name}": f"{HF_URL}/{file_name}" for file_name in ("benchmark.jsonl", "question_graphs.jsonl")}

    def build_slice(self, raw_dir: Path, num_questions: int, seed: int) -> list[MultipleChoiceQuestion]:
        """Sample questions at random and give each its gold path triples plus distractors."""
        benchmark = read_jsonl(raw_dir / "hiddenpathqa/benchmark.jsonl")
        rng = random.Random(seed)
        picked = {row["question_id"]: row for row in rng.sample(benchmark, min(num_questions, len(benchmark)))}
        graphs = _read_graphs(raw_dir / "hiddenpathqa/question_graphs.jsonl", picked.keys())
        return [_question(question_id, row, graphs[question_id], rng) for question_id, row in picked.items()]


def parse_path(path: str) -> list[Triple]:
    """Split a path string into triples: 'A --> (r1) --> B --> (r2) --> C' -> [(A, r1, B), (B, r2, C)].

    Relations are lowercased.
    """
    parts = PATH_STEP.split(path.strip())
    return [Triple(parts[index], parts[index + 1].lower(), parts[index + 2]) for index in range(0, len(parts) - 2, 2)]


def is_noise_entity(name: str) -> bool:
    """Whether an entity is a bare Wikidata id, a category/template page or a Wikimedia page."""
    return bool(WIKIDATA_ID.fullmatch(name)) or name.startswith(("Category:", "Template:")) or "Wikimedia" in name


def is_clean_triple(triple: Triple) -> bool:
    """Whether a candidate triple is usable as a distractor (no meta relation, no noise entity)."""
    return triple.relation not in META_RELATIONS and not is_noise_entity(triple.head) and not is_noise_entity(triple.tail)


def _read_graphs(path: Path, question_ids: Collection[int]) -> dict[int, dict[str, Any]]:
    """Load the graphs of the given questions only; the file is ~2 GB, so other lines are not parsed."""
    graphs: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            question_id = int(QUESTION_ID.match(line).group(1))
            if question_id in question_ids:
                graphs[question_id] = json.loads(line)["graph"]
    return graphs


def _question(question_id: int, row: dict[str, Any], graph: dict[str, Any], rng: random.Random) -> MultipleChoiceQuestion:
    """Turn one benchmark row and its graph into a question."""
    gold = [triple for start in graph["start_graphs"] for path in start["gold_paths"] for triple in parse_path(path)]
    pool = sorted({triple for path in graph["candidate_paths"] for triple in parse_path(path) if is_clean_triple(triple)})
    given_entity = row["given_entity"]
    return MultipleChoiceQuestion(
        id=f"hpqa-{question_id}",
        text=row["question"],
        q_entities=(given_entity,) if isinstance(given_entity, str) else tuple(given_entity),
        subgraph=tuple(add_distractors(gold, pool, neighbour_index(pool), rng)),
        options={key.upper(): row[key] for key in OPTION_KEYS},
        answer=row["answer"].upper(),
        meta={"question_type": row["type"], "num_hops": len(set(gold))},
    )
