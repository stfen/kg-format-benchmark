import random

import pytest

from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.benchmarks.sources.biostrat import _stratify_by_hops
from kg_format_benchmark.benchmarks.sources.hiddenpathqa import (
    is_clean_triple,
    is_noise_entity,
    open_answer,
    parse_path,
    path_entities,
)
from kg_format_benchmark.benchmarks.sources.latamqa import clean_text, cue_words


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
