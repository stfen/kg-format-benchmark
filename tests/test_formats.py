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


def test_every_condition_except_no_kg_has_a_format():
    assert set(FORMATS) == set(Condition) - {Condition.NO_KG}
    assert all(FORMATS[condition].name is condition for condition in FORMATS)


def test_lookup_by_plain_string():
    assert FORMATS["turtle"] is FORMATS[Condition.TURTLE]
    assert Condition("json") is Condition.JSON


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_renders_every_fact(name):
    text = FORMATS[name].render(TRIPLES)
    for head, _, tail in TRIPLES:
        assert head.split()[0] in text and tail.split()[0] in text


@pytest.mark.parametrize("name", FORMATS)
def test_empty_subgraph(name):
    assert isinstance(FORMATS[name].render([]), str)
