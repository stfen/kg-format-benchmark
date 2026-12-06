"""Answer aliases: other names of gold answers (from Wikidata), so a correct synonym is not scored wrong."""

import json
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

LOOKUPS_DIR = ".lookups"  # under the aliases dir: answer -> qid matches saved as they are found


def build_aliases(names: Sequence[BenchmarkName], slices_dir: Path, aliases_dir: Path) -> None:
    """Fetch aliases for every gold answer of each benchmark's slice and write its alias file.

    Every Wikidata match is appended to `<aliases_dir>/.lookups/<benchmark>.jsonl` as soon as it is
    found, so an interrupted run (rate limiting, Ctrl+C) continues where it stopped. The file is removed
    once the benchmark's alias file is written.
    """
    client = WikidataClient()
    for name in names:
        answers = gold_answers(read_slice(slices_dir / f"{name}.jsonl"))
        lookups_path = aliases_dir / LOOKUPS_DIR / f"{name}.jsonl"
        lookups_path.parent.mkdir(parents=True, exist_ok=True)
        with lookups_path.open("a", encoding="utf-8") as lookups_file:

            def save_lookup(answer: str, qid: str | None) -> None:
                """Append one answer's match to the lookups file right away."""
                lookups_file.write(json.dumps({"answer": answer, "qid": qid}, ensure_ascii=False) + "\n")
                lookups_file.flush()

            entries = fetch_aliases(answers, client, read_lookups(lookups_path), save_lookup, label=name)
        write_aliases(alias_path(aliases_dir, name), entries)
        lookups_path.unlink()
        matched = sum(entry.qid is not None for entry in entries.values())
        with_aliases = sum(bool(entry.aliases) for entry in entries.values())
        print(f"{name}: {len(answers)} answers, {matched} matched on Wikidata, {with_aliases} with aliases")


def read_lookups(path: Path) -> dict[str, str | None]:
    """Answer -> Wikidata id saved by an interrupted run; a half-written last line is ignored."""
    lookups: dict[str, str | None] = {}
    if not path.exists():
        return lookups
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        lookups[record["answer"]] = record["qid"]
    return lookups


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
