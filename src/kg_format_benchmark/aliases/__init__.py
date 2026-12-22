"""Answer aliases: other names of gold answers (from Wikidata), so a correct synonym is not scored wrong."""

from kg_format_benchmark.aliases.build import build_aliases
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
