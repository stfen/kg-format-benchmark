"""Answer aliases: other names of gold answers (from Wikidata), so a correct synonym is not scored wrong."""

from collections.abc import Sequence
from pathlib import Path

from kg_format_benchmark.aliases.store import (
    alias_path,
    gold_answers,
    question_aliases,
    read_aliases,
    write_aliases,
)
from kg_format_benchmark.aliases.wikidata import (
    AliasEntry,
    WikidataClient,
    fetch_aliases,
)
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.benchmarks.jsonl import read_slice


def build_aliases(names: Sequence[BenchmarkName], slices_dir: Path, aliases_dir: Path) -> None:
    """Fetch aliases for every gold answer of each benchmark's slice and write its alias file."""
    client = WikidataClient()
    for name in names:
        answers = gold_answers(read_slice(slices_dir / f"{name}.jsonl"))
        entries = fetch_aliases(answers, client)
        write_aliases(alias_path(aliases_dir, name), entries)
        matched = sum(entry.qid is not None for entry in entries.values())
        with_aliases = sum(bool(entry.aliases) for entry in entries.values())
        print(f"{name}: {len(answers)} answers, {matched} matched on Wikidata, {with_aliases} with aliases")


__all__ = [
    "AliasEntry",
    "WikidataClient",
    "alias_path",
    "build_aliases",
    "fetch_aliases",
    "gold_answers",
    "question_aliases",
    "read_aliases",
    "write_aliases",
]
