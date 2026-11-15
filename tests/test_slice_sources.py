import random

import pytest

from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.benchmarks.sources.biostrat import _stratify_by_hops
from kg_format_benchmark.benchmarks.sources.hiddenpathqa import is_clean_triple, is_noise_entity, parse_path
from kg_format_benchmark.benchmarks.sources.latamqa import clean_text, cue_words


def test_parse_path_multi_hop():
    path = "Marie-Louise Pasteur --> (Father) --> Jean-Baptiste Pasteur -->( Sibling of )--> X"
    assert parse_path(path) == [
        Triple("Marie-Louise Pasteur", "father", "Jean-Baptiste Pasteur"),
        Triple("Jean-Baptiste Pasteur", "sibling of", "X"),
    ]


def test_parse_path_without_steps():
    assert parse_path("Lonely Entity") == []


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
