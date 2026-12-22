"""Where a reply's answer comes from (D6): the gold answer, another entity of the given facts, or outside them.

Replies are classified from the prediction rows plus the slices: `materialize` rebuilds the triples each prompt
showed, so the classes can be recomputed at any time. `no_kg` shows no facts, so its wrong answers are `outside`.
"""

from collections.abc import Hashable, Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

from kg_format_benchmark.analysis.frame import CELL_COLUMNS, ordered
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import (
    LEGACY_VARIANT_ID,
    Variant,
    answer_in_context,
    entities_of,
    materialize,
    name_forms,
    subgraph_sha256,
)
from kg_format_benchmark.scoring.normalize import normalize

type QuestionIndex = Mapping[tuple[str, str], Question]  # (benchmark, question id) -> question
type Rebuilt = tuple[tuple[Triple, ...], str] | None  # a variant's triples and their checksum; None: not rebuildable


class ReplyClass(StrEnum):
    """What a reply's first answer is, given the facts the prompt showed."""

    GOLD = "gold"  # a gold answer or one of its aliases
    CONTEXT_ENTITY = "context_entity"  # wrong, but an entity named in the given facts
    OUTSIDE = "outside"  # wrong, and not in the given facts
    EMPTY = "empty"  # no answer could be read from the reply


def classify_reply(parsed: Sequence[str], correct: bool, triples: Iterable[Triple]) -> ReplyClass:
    """The class of a reply from its parsed answers, whether its first answer is correct, and the triples shown."""
    if correct:
        return ReplyClass.GOLD
    if not parsed:
        return ReplyClass.EMPTY
    if normalize(parsed[0]) in name_forms(entities_of(triples)):
        return ReplyClass.CONTEXT_ENTITY
    return ReplyClass.OUTSIDE


def with_reply_classes(frame: pd.DataFrame, questions: QuestionIndex) -> pd.DataFrame:
    """The frame with `reply_class` and a recomputed `answer_in_context` for every row whose triples can be rebuilt.

    A reply counts as correct by Hits@1 with answer aliases. Rows stay unclassified (missing) when their question is
    not in the slices, when they come from before subgraph variants (that subgraph is not in the v2 slices), or when
    the rebuilt triples do not match the row's `subgraph_sha256` (the slice changed since the run).
    """
    cache: dict[tuple[str, str, str], Rebuilt] = {}
    classes, in_context = [], []
    for row in frame.to_dict("records"):
        triples = _shown_triples(row, questions, cache)
        if triples is None:
            classes.append(None)
            in_context.append(None)
            continue
        aliases = row.get("gold_aliases")
        names = [*row["gold"], *(alias for forms in (aliases if isinstance(aliases, dict) else {}).values() for alias in forms)]
        shown = () if row["condition"] == Condition.NO_KG else triples
        classes.append(classify_reply(row["parsed"], row["hits_at_1_alias"] == 1, shown).value)
        in_context.append(answer_in_context(triples, names))
    return frame.assign(reply_class=classes, answer_in_context=in_context)


def reply_class_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per cell: how many replies were classified, the share of each class, `answer_in_context` and Hits@1."""
    classified = frame[frame["reply_class"].notna()]
    rows = []
    for cell, group in classified.groupby(CELL_COLUMNS, sort=False):
        shares = group["reply_class"].value_counts(normalize=True)
        rows.append(
            {
                **dict(zip(CELL_COLUMNS, cell, strict=True)),
                "replies": len(group),
                **{reply_class.value: float(shares.get(reply_class.value, 0.0)) for reply_class in ReplyClass},
                "answer_in_context": group["answer_in_context"].astype(float).mean(),
                "hits_at_1": group["hits_at_1"].mean(),
            }
        )
    return ordered(pd.DataFrame(rows))


def load_questions(slices_dir: Path, benchmarks: Iterable[str]) -> dict[tuple[str, str], Question]:
    """(benchmark, question id) -> question, from the slice files of the benchmarks that have one in `slices_dir`."""
    index: dict[tuple[str, str], Question] = {}
    for benchmark in benchmarks:
        path = slices_dir / f"{benchmark}.jsonl"
        if path.exists():
            index.update({(benchmark, question.id): question for question in read_slice(path)})
    return index


def _shown_triples(
    row: Mapping[Hashable, Any], questions: QuestionIndex, cache: dict[tuple[str, str, str], Rebuilt]
) -> tuple[Triple, ...] | None:
    """The triples of the row's variant, rebuilt from the slice; None if they cannot be rebuilt or do not match."""
    key = (row["benchmark"], row["question_id"], row["variant"])
    if key not in cache:
        question = questions.get(key[:2])
        if question is None or row["variant"] == LEGACY_VARIANT_ID:
            cache[key] = None
        else:
            triples = materialize(question, Variant(int(row["subgraph_seed"]), row["noise"], row["ablation"]))
            cache[key] = (triples, subgraph_sha256(triples))
    rebuilt = cache[key]
    if rebuilt is None:
        return None
    triples, checksum = rebuilt
    expected = row.get("subgraph_sha256")
    return None if isinstance(expected, str) and expected != checksum else triples
