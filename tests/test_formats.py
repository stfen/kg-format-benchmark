import json

import pytest

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import (
    FORMATS,
    EdgeList,
    Format,
    Json,
    NaturalLanguage,
    Turtle,
    relation_label,
)
from kg_format_benchmark.models.formats.utils import time_fields, time_phrase
from kg_format_benchmark.models.types import Triple

TRIPLES = [
    Triple("Spy Hard", "has_genre", "Action"),
    Triple("Epic Movie", "written_by", "Jason Friedberg"),
    Triple("Spy Hard", "has_genre", "Comedy"),
    Triple("Spy Hard", "release_year", "1996"),
]


@pytest.mark.parametrize(
    ("relation", "label"),
    [
        ("people.person.place_of_birth", "place of birth"),
        ("directed_by", "directed by"),
        ("sex or gender", "sex or gender"),
    ],
)
def test_relation_label(relation, label):
    assert relation_label(relation) == label


def test_edge_list():
    assert EdgeList().render(TRIPLES[:2]) == "(Spy Hard, has genre, Action)\n(Epic Movie, written by, Jason Friedberg)"


def test_natural_language():
    assert NaturalLanguage().render(TRIPLES[:2]) == "Spy Hard has genre Action. Epic Movie written by Jason Friedberg."


def test_json_groups_by_subject_and_unwraps_singletons():
    assert json.loads(Json().render(TRIPLES)) == {
        "Spy Hard": {"has genre": ["Action", "Comedy"], "release year": "1996"},
        "Epic Movie": {"written by": "Jason Friedberg"},
    }


def test_json_keeps_non_ascii():
    assert "Miño" in Json().render([Triple("Fausto Miño", "nació en", "Ecuador")])


def test_turtle():
    assert Turtle().render(TRIPLES) == (
        "@prefix ex: <http://example.org/> .\n"
        "ex:Spy_Hard ex:has_genre ex:Action, ex:Comedy ;\n"
        "    ex:release_year ex:1996 .\n"
        "ex:Epic_Movie ex:written_by ex:Jason_Friedberg ."
    )


def test_turtle_iri_of_punctuation_only_name():
    assert "ex:_" in Turtle().render([Triple("?!", "r", "x")])


def test_turtle_custom_prefix():
    assert Turtle(prefix="http://kg.test/").render([]) == "@prefix ex: <http://kg.test/> ."


def test_format_is_abstract():
    with pytest.raises(TypeError):
        Format()


TEMPORAL = [
    Triple("Thomas Reed", "position held", "member of the Maine House", "1868", "1869"),
    Triple("Thomas Reed", "award received", "Medal", "1890", "1890"),
    Triple("Thomas Reed", "position held", "Speaker", "1889", None),
]


@pytest.mark.parametrize(
    ("triple", "phrase", "fields"),
    [
        (TEMPORAL[0], "from 1868 to 1869", {"start": "1868", "end": "1869"}),
        (TEMPORAL[1], "in 1890", {"time": "1890"}),
        (TEMPORAL[2], "since 1889", {"start": "1889"}),
        (Triple("a", "r", "b", None, "1900"), "until 1900", {"end": "1900"}),
        (Triple("a", "r", "b"), "", {}),
    ],
)
def test_time_phrase_and_fields(triple, phrase, fields):
    assert time_phrase(triple) == phrase
    assert time_fields(triple) == fields


def test_edge_list_with_time():
    assert EdgeList().render(TEMPORAL[:2] + TRIPLES[:1]) == (
        "(Thomas Reed, position held, member of the Maine House, from 1868 to 1869)\n"
        "(Thomas Reed, award received, Medal, in 1890)\n"
        "(Spy Hard, has genre, Action)"
    )


def test_natural_language_with_time():
    assert NaturalLanguage().render(TEMPORAL[1:2]) == "Thomas Reed award received Medal in 1890."


def test_json_with_time():
    assert json.loads(Json().render(TEMPORAL)) == {
        "Thomas Reed": {
            "position held": [
                {"object": "member of the Maine House", "start": "1868", "end": "1869"},
                {"object": "Speaker", "start": "1889"},
            ],
            "award received": {"object": "Medal", "time": "1890"},
        }
    }


def test_turtle_with_time():
    assert Turtle().render(TEMPORAL[:2]) == (
        "@prefix ex: <http://example.org/> .\n"
        'ex:Thomas_Reed ex:position_held ex:member_of_the_Maine_House {| ex:start "1868" ; ex:end "1869" |} ;\n'
        '    ex:award_received ex:Medal {| ex:time "1890" |} .'
    )


def test_every_condition_except_no_kg_has_a_format():
    assert set(FORMATS) == set(Condition) - {Condition.NO_KG}
    assert all(FORMATS[condition].name is condition for condition in FORMATS)


def test_lookup_by_plain_string():
    assert FORMATS["turtle"] is FORMATS[Condition.TURTLE]
    assert Condition("json") is Condition.JSON


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_renders_every_fact(name):
    text = FORMATS[name].render(TRIPLES + TEMPORAL)
    for triple in TRIPLES + TEMPORAL:
        assert triple.head.split()[0] in text and triple.tail.split()[0] in text
    for triple in TEMPORAL:
        assert triple.start in text


@pytest.mark.parametrize("name", FORMATS)
def test_empty_subgraph(name):
    assert isinstance(FORMATS[name].render([]), str)
