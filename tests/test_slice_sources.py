import random

import pytest

from kg_format_benchmark.benchmarks.sources.base import rows_by_id
from kg_format_benchmark.benchmarks.sources.biostrat import _stratify_by_hops
from kg_format_benchmark.benchmarks.sources.chronoqg import (
    _split_counts,
    has_unlabelled_entity,
    is_usable,
    question_entities,
    support_facts,
)
from kg_format_benchmark.benchmarks.sources.hiddenpathqa import (
    is_clean_triple,
    is_noise_entity,
    open_answer,
    parse_path,
    path_entities,
)
from kg_format_benchmark.benchmarks.sources.latamqa import clean_text, cue_words
from kg_format_benchmark.models.types import Triple


def test_parse_path_multi_hop():
    path = "Marie-Louise Pasteur --> (Father) --> Jean-Baptiste Pasteur -->( Sibling of )--> X"
    assert parse_path(path) == [
        Triple("Marie-Louise Pasteur", "father", "Jean-Baptiste Pasteur"),
        Triple("Jean-Baptiste Pasteur", "sibling of", "X"),
    ]


def test_parse_path_without_steps():
    assert parse_path("Lonely Entity") == []


def test_path_entities_joins_two_paths():
    path = "Path1: A --> (field of work) --> Egyptology || Path2: B --> (named after) --> C -->( field of work )--> Egyptology"
    assert path_entities(path) == ["A", "Egyptology", "B", "C", "Egyptology"]


def hpqa_row(**changes):
    """A HiddenPathQA benchmark row whose correct option (A) is the end of its path."""
    row = {
        "type": "compressed_only",
        "path": "Marie-Louise Pasteur --> (father) --> Louis Pasteur --> (father) --> Jean-Joseph Pasteur",
        "a": "Jean-Joseph Pasteur",
        "b": "Marie Pasteur",
        "c": "Q42",
        "d": "Camille Pasteur",
        "e": "None",
        "answer": "a",
    }
    return row | changes


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "Jean-Joseph Pasteur"),
        ({"a": "louis pasteur "}, "louis pasteur"),  # intermediate entity; case and spaces ignored
        ({"answer": "b"}, None),  # not on the path
        ({"answer": "e"}, None),  # option E "None": the true entity is not given
        ({"type": "cause_and_effect"}, None),  # options are sentences
        ({"answer": "c", "path": "X --> (r) --> Q42"}, None),  # bare Wikidata id
    ],
)
def test_open_answer(changes, expected):
    assert open_answer(hpqa_row(**changes)) == expected


@pytest.mark.parametrize(
    ("name", "noise"),
    [
        ("Q42", True),
        ("Category:Painters", True),
        ("Template:Infobox", True),
        ("Wikimedia disambiguation page", True),
        ("Q42 Douglas Adams", False),
        ("Louis Pasteur", False),
    ],
)
def test_is_noise_entity(name, noise):
    assert is_noise_entity(name) is noise


def test_is_clean_triple():
    assert is_clean_triple(Triple("Louis Pasteur", "award received", "Copley Medal"))
    assert not is_clean_triple(Triple("Louis Pasteur", "different from", "Pasteur"))
    assert not is_clean_triple(Triple("Q1", "instance of", "human"))


def test_clean_text():
    assert clean_text(' "Fausto   Miño"\n ') == "Fausto Miño"
    assert clean_text(2007) == "2007"


def test_cue_words_keeps_long_words_only():
    assert cue_words("¿Qué significa el álbum SerraCosteño?") == {"significa", "álbum", "serracosteño"}


def test_stratify_by_hops_splits_evenly_with_remainder_to_low_hops():
    rows = [{"num_hops": hops, "index": index} for hops in (1, 2, 3) for index in range(50)]
    picked = _stratify_by_hops(rows, 10, random.Random(0))
    counts = {hops: sum(row["num_hops"] == hops for row in picked) for hops in (1, 2, 3)}
    assert counts == {1: 4, 2: 3, 3: 3}


def chrono_fact(subject, obj, start=1868, end=1869, relation="position held"):
    """One ChronoQG subgraph fact."""
    return {"subject": subject, "relation": relation, "object": obj, "start": start, "end": end, "time_type": "interval"}


def chrono_row(**changes):
    """A verified ChronoQG record answered by Thomas Brackett Reed."""
    row = {
        "subgraph": [
            chrono_fact("Edward Nealley", "Maine House", 1876, 1878),
            chrono_fact("Thomas Brackett Reed", "Maine House"),
            chrono_fact("Thomas Brackett Reed", "Maine House"),  # duplicate under another fact id
        ],
        "answer": "Thomas Brackett Reed",
        "metadata": {"verified_pass": True},
    }
    return row | changes


def test_support_facts_are_temporal_triples_without_duplicates():
    assert support_facts(chrono_row()) == [
        Triple("Edward Nealley", "position held", "Maine House", "1876", "1878"),
        Triple("Thomas Brackett Reed", "position held", "Maine House", "1868", "1869"),
    ]


@pytest.mark.parametrize(
    ("changes", "usable"),
    [
        ({}, True),
        ({"metadata": {"verified_pass": False}}, False),
        ({"answer": "Someone Else"}, False),
        ({"subgraph": [chrono_fact("Thomas Brackett Reed", "E20940127")]}, False),
        ({"subgraph": [chrono_fact("Thomas Brackett Reed", f"Office {index}") for index in range(41)]}, False),
    ],
)
def test_chronoqg_is_usable(changes, usable):
    assert is_usable(chrono_row(**changes)) is usable


def test_has_unlabelled_entity():
    assert has_unlabelled_entity([Triple("Q42", "r", "x")])
    assert not has_unlabelled_entity([Triple("Q42 Douglas Adams", "r", "E-Street Band")])


def test_question_entities_are_named_subgraph_entities_except_the_answer():
    facts = support_facts(chrono_row())
    text = "Who served in the maine house before Edward Nealley?"
    assert question_entities(text, facts, "Thomas Brackett Reed") == ("Edward Nealley", "Maine House")


def test_split_counts():
    assert _split_counts(10, 4) == [3, 3, 2, 2]


def test_stratify_gives_the_remainder_to_the_lowest_hops_whatever_their_numbering():
    rows = [{"num_hops": hops, "id": index} for index, hops in enumerate([2] * 5 + [3] * 5 + [4] * 5)]
    picked = _stratify_by_hops(rows, 7, random.Random(0))
    counts = {hops: sum(row["num_hops"] == hops for row in picked) for hops in (2, 3, 4)}
    assert counts == {2: 3, 3: 2, 4: 2}


def test_rows_by_id_keeps_the_requested_order():
    rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert rows_by_id(rows, ["c", "a"], lambda row: row["id"]) == [{"id": "c"}, {"id": "a"}]
    with pytest.raises(ValueError, match="'x'"):
        rows_by_id(rows, ["x"], lambda row: row["id"])


def test_default_benchmarks_are_open_answer_and_newer_than_the_default_models():
    from kg_format_benchmark.benchmarks import BENCHMARKS, DEFAULT_BENCHMARKS
    from kg_format_benchmark.llm.catalog import DEFAULT_MODELS, KNOWN_MODELS

    assert "LatamQA-Cine" not in DEFAULT_BENCHMARKS
    newest_model = max(KNOWN_MODELS[name].released for name in DEFAULT_MODELS)
    assert all(BENCHMARKS[name].released > newest_model for name in DEFAULT_BENCHMARKS)
