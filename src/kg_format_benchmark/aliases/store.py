"""Alias files (`data/aliases/<benchmark>.json`): other accepted names of each gold answer.

They are kept apart from the slices, so adding or editing aliases never changes a slice (or its
checksum), and a file can be reviewed and corrected by hand. Format:

    {"source": "wikidata", "fetched_at": "...",
     "answers": {"Itamar Franco": {"qid": "Q...", "aliases": ["Itamar Augusto Cautiero Franco"]}, ...}}
"""

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from kg_format_benchmark.aliases.wikidata import AliasEntry
from kg_format_benchmark.models.questions import OpenQuestion, Question
from kg_format_benchmark.scoring.normalize import normalize

MIN_ALIAS_LENGTH = 2  # normalized characters; shorter aliases ('a', 'x') match too much


def alias_path(aliases_dir: Path, benchmark: str) -> Path:
    """Where a benchmark's alias file lives."""
    return aliases_dir / f"{benchmark}.json"


def write_aliases(path: Path, entries: Mapping[str, AliasEntry], source: str = "wikidata") -> None:
    """Save alias entries, sorted by answer, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "source": source,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "answers": {answer: {"qid": entry.qid, "aliases": list(entry.aliases)} for answer, entry in sorted(entries.items())},
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_aliases(path: Path) -> dict[str, tuple[str, ...]]:
    """Answer -> its aliases from an alias file; empty if the file does not exist."""
    if not path.exists():
        return {}
    answers = json.loads(path.read_text(encoding="utf-8"))["answers"]
    return {answer: tuple(entry["aliases"]) for answer, entry in answers.items()}


def gold_answers(questions: Iterable[Question]) -> list[str]:
    """Every distinct gold answer of the open questions, in first-seen order."""
    return list(
        dict.fromkeys(answer for question in questions if isinstance(question, OpenQuestion) for answer in question.answers)
    )


def question_aliases(question: Question, table: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """The aliases that may count as a gold answer of this question.

    An alias is dropped when it is very short, or when it names another entity the question's subgraph
    variants can show (evidence or distractor pool), or another gold answer: counting it would reward the
    model for picking a fact it was given that is not the answer. Checking the whole pool gives every
    variant the same aliases.
    """
    if not isinstance(question, OpenQuestion):
        return {}
    gold = {normalize(answer) for answer in question.answers}
    shown = (*question.evidence, *question.distractor_pool)
    other_entities = {normalize(entity) for triple in shown for entity in (triple.head, triple.tail)} - gold
    result: dict[str, tuple[str, ...]] = {}
    for answer in question.answers:
        own = normalize(answer)
        kept = tuple(
            alias
            for alias in table.get(answer, ())
            if len(form := normalize(alias)) >= MIN_ALIAS_LENGTH and form not in other_entities and form not in gold - {own}
        )
        if kept:
            result[answer] = kept
    return result
