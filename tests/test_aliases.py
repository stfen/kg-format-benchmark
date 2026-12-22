import json
from typing import ClassVar

from kg_format_benchmark.aliases import (
    AliasEntry,
    WikidataClient,
    fetch_aliases,
    question_aliases,
    read_aliases,
    write_aliases,
)
from kg_format_benchmark.aliases.store import gold_answers
from kg_format_benchmark.models.questions import OpenQuestion
from kg_format_benchmark.models.types import Triple


class FakeWikidata(WikidataClient):
    """Answers search and entity requests from fixed data, like the Wikidata API would."""

    SEARCH: ClassVar[dict] = {
        "Itamar Franco": [{"id": "Q1", "match": {"type": "label", "text": "Itamar Franco"}}],
        "USA": [{"id": "Q30", "match": {"type": "alias", "text": "USA"}}],  # alias match: not used
        "Paris": [
            {"id": "Q90", "match": {"type": "label", "text": "Paris"}},
            {"id": "Q167646", "match": {"type": "label", "text": "Paris"}},
        ],
    }
    NAMES: ClassVar[dict] = {"Q1": ("Itamar Franco", "Itamar Augusto Cautiero Franco"), "Q90": ("Paris", "City of Light")}

    def __init__(self):
        self.requested_ids = []

    def exact_label_match(self, name):
        for result in self.SEARCH.get(name, []):
            if result["match"]["type"] == "label" and result["match"]["text"].casefold() == name.casefold():
                return result["id"]
        return None

    def names(self, qids):
        self.requested_ids.append(list(qids))
        return {qid: self.NAMES[qid] for qid in qids if qid in self.NAMES}


def test_fetch_aliases_uses_exact_label_matches_only():
    client = FakeWikidata()
    entries = fetch_aliases(["Itamar Franco", "USA", "Paris", "Unknown thing", "Paris"], client)
    assert entries == {
        "Itamar Franco": AliasEntry("Q1", ("Itamar Augusto Cautiero Franco",)),
        "Paris": AliasEntry("Q90", ("City of Light",)),  # top-ranked of the ambiguous labels
        "USA": AliasEntry(None, ()),
        "Unknown thing": AliasEntry(None, ()),
    }
    assert client.requested_ids == [["Q1", "Q90"]]


def test_alias_files_round_trip(tmp_path):
    path = tmp_path / "aliases" / "ChronoQG.json"
    write_aliases(path, {"Paris": AliasEntry("Q90", ("City of Light",)), "X": AliasEntry(None, ())})
    assert read_aliases(path) == {"Paris": ("City of Light",), "X": ()}
    assert json.loads(path.read_text(encoding="utf-8"))["answers"]["Paris"]["qid"] == "Q90"
    assert read_aliases(tmp_path / "missing.json") == {}


def test_question_aliases_drop_names_of_entities_any_variant_can_show_and_short_ones():
    question = OpenQuestion(
        id="q",
        text="?",
        q_entities=("A",),
        evidence=(Triple("A", "capital", "Paris"),),
        distractor_pool=(Triple("A", "near", "Lutetia"),),
        answers=("Paris",),
    )
    table = {"Paris": ("City of Light", "Lutetia", "P", "paris"), "Other": ("x",)}
    assert question_aliases(question, table) == {"Paris": ("City of Light", "paris")}


def test_gold_answers_are_distinct_and_ordered():
    first = OpenQuestion(id="1", text="?", q_entities=(), evidence=(), answers=("B", "A"))
    second = OpenQuestion(id="2", text="?", q_entities=(), evidence=(), answers=("A", "C"))
    assert gold_answers([first, second]) == ["B", "A", "C"]
