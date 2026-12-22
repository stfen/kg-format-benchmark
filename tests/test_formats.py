import hashlib
import json
from pathlib import Path

import pytest

from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import (
    FORMATS,
    EdgeList,
    Format,
    Json,
    MissingTemplateError,
    NaturalLanguage,
    NaturalLanguageNaive,
    Turtle,
    format_for,
    relation_label,
)
from kg_format_benchmark.models.formats.turtle import local_name
from kg_format_benchmark.models.formats.utils import time_fields, time_phrase
from kg_format_benchmark.models.formats.verbalization import TemplateKind, read_templates, sentence, verbalization_path
from kg_format_benchmark.models.formats.verbalization_check import check_templates, question_triples, template_problems
from kg_format_benchmark.models.ordering import TripleOrder, order_triples
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import FILL_TO_40, Variant, materialize

DATA_DIR = Path(__file__).parent.parent / "data"
OPEN_BENCHMARKS = ("BioStrat-QA", "HiddenPathQA", "ChronoQG")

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
        ("consideró a Mil nubes de paz... como un", "consideró a Mil nubes de paz... como un"),  # free text kept
        ("dr. who", "dr. who"),
    ],
)
def test_relation_label(relation, label):
    assert relation_label(relation) == label


def test_edge_list():
    assert EdgeList().render(TRIPLES[:2]) == "(Spy Hard, has genre, Action)\n(Epic Movie, written by, Jason Friedberg)"


def test_natural_language_naive():
    assert NaturalLanguageNaive().render(TRIPLES[:2]) == "Spy Hard has genre Action. Epic Movie written by Jason Friedberg."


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
    assert r"ex:\?\!" in Turtle().render([Triple("?!", "r", "x")])


@pytest.mark.parametrize(
    ("name", "local"),
    [
        ("Hooker's", r"Hooker\'s"),
        ("Hooker s", "Hooker_s"),
        ("snake_case", r"snake\_case"),
        ("U.S.", r"U\.S\."),
        ("Fausto Miño", "Fausto_Miño"),
        ('say "hi"', "say_%22hi%22"),
        ("", ""),
    ],
)
def test_turtle_local_names(name, local):
    assert local_name(name) == local


def test_turtle_local_names_never_collide():
    names = ["Hooker's", "Hooker s", "Hooker_s", "Hooker-s", "Hooker.s", "Hooker%s", "Hooker%25s", "Hooker\ts"]
    assert len({local_name(name) for name in names}) == len(names)


def test_turtle_custom_prefix():
    assert Turtle(prefix="http://kg.test/").render([]) == "@prefix ex: <http://kg.test/> ."


def test_format_is_abstract():
    with pytest.raises(TypeError):
        Format()  # pyright: ignore[reportAbstractUsage]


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


def test_natural_language_naive_with_time():
    assert NaturalLanguageNaive().render(TEMPORAL[1:2]) == "Thomas Reed award received Medal in 1890."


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


def test_every_text_condition_has_a_format():
    assert set(FORMATS) == set(Condition) - {Condition.NO_KG, Condition.NATURAL_LANGUAGE}
    assert all(FORMATS[condition].name is condition for condition in FORMATS)
    for condition in set(Condition) - {Condition.NO_KG}:
        assert format_for(condition, TEMPLATES).name is condition


def test_conditions_in_report_order():
    assert [condition.value for condition in Condition] == [
        "no_kg",
        "edge_list",
        "natural_language_naive",
        "natural_language",
        "json",
        "turtle",
    ]


def test_natural_language_needs_templates():
    with pytest.raises(MissingTemplateError):
        format_for(Condition.NATURAL_LANGUAGE)


def test_lookup_by_plain_string():
    assert FORMATS["turtle"] is FORMATS[Condition.TURTLE]  # pyright: ignore[reportArgumentType]
    assert Condition("json") is Condition.JSON


@pytest.mark.parametrize("name", FORMATS)
def test_every_format_renders_every_fact(name):
    text = FORMATS[name].render(TRIPLES + TEMPORAL)
    for triple in TRIPLES + TEMPORAL:
        assert triple.head.split()[0] in text and triple.tail.split()[0] in text
    for triple in TEMPORAL:
        assert str(triple.start) in text


@pytest.mark.parametrize("name", FORMATS)
def test_empty_subgraph(name):
    assert isinstance(FORMATS[name].render([]), str)


def test_order_as_built_keeps_the_slice_order():
    assert order_triples(TRIPLES, TripleOrder.AS_BUILT, 0, "q1") == tuple(TRIPLES)


def test_grouped_order_keeps_subjects_and_relations_together_whatever_the_input_order():
    grouped = order_triples(TRIPLES, TripleOrder.GROUPED_BY_SUBJECT, 0, "q1")
    heads = [triple.head for triple in grouped]
    assert heads == sorted(heads, key=heads.index)  # each subject in one block
    assert grouped == order_triples(TRIPLES[::-1], TripleOrder.GROUPED_BY_SUBJECT, 0, "q1")
    assert Json().render(grouped) == Json().render(order_triples(grouped, TripleOrder.GROUPED_BY_SUBJECT, 0, "q1"))


def test_grouped_order_of_shared_triples_does_not_depend_on_added_ones():
    for seed in range(20):
        subset = order_triples(TRIPLES[1:3], TripleOrder.GROUPED_BY_SUBJECT, seed, "q1")
        full = order_triples(TRIPLES, TripleOrder.GROUPED_BY_SUBJECT, seed, "q1")
        assert subset == tuple(triple for triple in full if triple in subset)


def test_grouped_order_of_subjects_depends_on_the_seed():
    orders = {order_triples(TRIPLES, TripleOrder.GROUPED_BY_SUBJECT, seed, "q1")[0].head for seed in range(20)}
    assert orders == {"Spy Hard", "Epic Movie"}


TEMPLATES = {
    "has_genre": {TemplateKind.PLAIN: "{head} has the genre {tail}."},
    "written_by": {TemplateKind.PLAIN: "{head} was written by {tail}."},
    "release_year": {TemplateKind.PLAIN: "{head} was released in {tail}."},
    "position held": {
        TemplateKind.PLAIN: "{head} holds the position {tail}.",
        TemplateKind.INTERVAL: "{head} held the position {tail} from {start} to {end}.",
        TemplateKind.POINT: "{head} held the position {tail} in {time}.",
    },
    "award received": {
        TemplateKind.PLAIN: "{head} received {tail}.",
        TemplateKind.INTERVAL: "{head} received {tail} from {start} to {end}.",
        TemplateKind.POINT: "{head} received {tail} in {time}.",
    },
}


def test_natural_language_renders_each_triple_with_its_template_in_the_given_order():
    assert NaturalLanguage(TEMPLATES).render(TRIPLES[1::-1] + TEMPORAL[:2]) == (
        "Epic Movie was written by Jason Friedberg. Spy Hard has the genre Action."
        " Thomas Reed held the position member of the Maine House from 1868 to 1869."
        " Thomas Reed received Medal in 1890."
    )


def test_a_name_ending_in_a_period_does_not_get_a_second_one():
    team = Triple("Chris Iwelumo", "position held", "Charlton Athletic F.C.")
    assert sentence(team, TEMPLATES) == "Chris Iwelumo holds the position Charlton Athletic F.C."
    assert sentence(team._replace(start="2007", end="2008"), TEMPLATES).endswith("F.C. from 2007 to 2008.")
    assert sentence(Triple("U.S.", "has_genre", "Drama"), TEMPLATES) == "U.S. has the genre Drama."


@pytest.mark.parametrize(
    "triple",
    [
        Triple("Spy Hard", "directed_by", "Rick Friedberg"),  # no template for the relation
        Triple("Spy Hard", "has_genre", "Comedy", "1996", "1996"),  # no template_point
        TEMPORAL[2],  # only a start: no template fits
    ],
)
def test_natural_language_has_no_fallback_wording(triple):
    with pytest.raises(MissingTemplateError):
        NaturalLanguage(TEMPLATES).render([triple])


@pytest.mark.parametrize(
    ("benchmark", "triple", "expected"),
    [
        (
            "BioStrat-QA",
            Triple("SMARCA5", "ppi", "CDT1"),
            "SMARCA5 and CDT1 have a protein-protein interaction.",
        ),
        (
            "BioStrat-QA",
            Triple("Amoxicillin", "indication", "streptococcal pneumonia"),
            "One of Amoxicillin and streptococcal pneumonia is a drug indicated for the other.",
        ),
        (
            "HiddenPathQA",
            Triple("George Orwell", "child", "Richard Blair"),
            "George Orwell is a parent of Richard Blair.",
        ),
        (
            "HiddenPathQA",
            Triple("Smithsonian Institution", "headquarters location", "Washington, D.C."),
            "Smithsonian Institution is headquartered in Washington, D.C.",
        ),
        (
            "ChronoQG",
            Triple("Maurício Corrêa", "position held", "Brazilian senator", "1987", "1992"),
            "Maurício Corrêa held the position Brazilian senator from 1987 to 1992.",
        ),
        (
            "ChronoQG",
            Triple("Itamar Franco", "position held", "Brazilian senator", "2011", "2011"),
            "Itamar Franco held the position Brazilian senator in 2011.",
        ),
        (
            "ChronoQG",
            Triple("Itamar Franco", "position held", "Brazilian senator"),
            "Itamar Franco holds the position Brazilian senator.",
        ),
        (
            "ChronoQG",
            Triple("Chris Iwelumo", "member of sports team", "Charlton Athletic F.C.", "2007", "2008"),
            "Chris Iwelumo was a member of the sports team Charlton Athletic F.C. from 2007 to 2008.",
        ),
    ],
)
def test_golden_sentences_from_the_benchmark_templates(benchmark, triple, expected):
    assert sentence(triple, read_templates(verbalization_path(DATA_DIR / "verbalization", benchmark))) == expected


@pytest.mark.parametrize("benchmark", ["BioStrat-QA", "HiddenPathQA"])
def test_a_temporal_triple_of_a_timeless_benchmark_is_an_error(benchmark):
    templates = read_templates(verbalization_path(DATA_DIR / "verbalization", benchmark))
    relation = next(iter(templates))
    with pytest.raises(MissingTemplateError):
        sentence(Triple("A", relation, "B", "1990", "1991"), templates)


@pytest.mark.parametrize("benchmark", OPEN_BENCHMARKS)
def test_templates_cover_every_evidence_and_pool_triple_of_the_slices(benchmark):
    templates = read_templates(verbalization_path(DATA_DIR / "verbalization", benchmark))
    report = check_templates(templates, question_triples(read_slice(DATA_DIR / "slices" / f"{benchmark}.jsonl")))
    assert report.problems == ()
    assert report.triples > 0


def test_check_passes_clean_templates_and_lists_unused_ones_as_info():
    report = check_templates(TEMPLATES, TRIPLES + TEMPORAL[:2] + TRIPLES[:1])
    assert (report.relations, report.triples, report.problems, report.unused) == (5, 6, (), ())
    assert check_templates(TEMPLATES, TRIPLES[:1]).unused == ("written_by", "release_year", "position held", "award received")


@pytest.mark.parametrize(
    ("templates", "triple", "problem"),
    [
        ({}, TRIPLES[0], "missing relation 'has_genre'"),
        (TEMPLATES, TEMPORAL[2], "only one time field"),
        (TEMPLATES, Triple("Spy Hard", "has_genre", "Comedy", "1996", "1997"), "missing template_time"),
        ({"has_genre": {TemplateKind.INTERVAL: "{head} {tail} {start} {end}."}}, TRIPLES[0], "missing template"),
    ],
)
def test_check_reports_missing_templates(templates, triple, problem):
    report = check_templates(templates, [triple])
    assert len(report.problems) == 1 and problem in report.problems[0]


@pytest.mark.parametrize(
    ("kind", "template", "problem"),
    [
        (TemplateKind.PLAIN, "{head} has the genre.", "{tail} appears 0 times"),
        (TemplateKind.PLAIN, "{head} and {head} like {tail}.", "{head} appears 2 times"),
        (TemplateKind.POINT, "{head} received {tail}.", "{time} appears 0 times"),
        (TemplateKind.INTERVAL, "{head} received {tail} in {time}.", "unknown placeholder {time}"),
        (TemplateKind.PLAIN, "{head}'s genre is {tail}.", "text glued onto {head}"),
        (TemplateKind.PLAIN, "{head} has the genre the{tail}.", "text glued onto {tail}"),
        (TemplateKind.PLAIN, "{head} has the genre {tail}", "does not end with '.'"),
        (TemplateKind.PLAIN, "{head} is a film. It has the genre {tail}.", "more than one sentence"),
        (TemplateKind.PLAIN, "{head} has the genre {{tail}}.", "stray brace"),
    ],
)
def test_check_reports_invalid_templates(kind, template, problem):
    assert problem in template_problems(kind, template)


def test_valid_templates_have_no_problems():
    assert all(not template_problems(kind, text) for entry in TEMPLATES.values() for kind, text in entry.items())
    assert not template_problems(TemplateKind.PLAIN, "{head} is located in {tail} (a city).")


def test_an_invalid_template_fails_the_check_for_a_triple_that_uses_it():
    broken = {**TEMPLATES, "has_genre": {TemplateKind.PLAIN: "{head} is a genre."}}
    assert check_templates(broken, TRIPLES[:1]).problems == (
        "'has_genre' template: {tail} appears 0 times: '{head} is a genre.'",
    )


SNAPSHOTS = {  # sha256 of every slice question's variant s0 rendered by the formats before T08b (commit e9e6486)
    Condition.EDGE_LIST: "c541e6d0ac3510acecc19494f61ec8952cfb7b93e3620e902eec053c7e5cb9b0",
    Condition.NATURAL_LANGUAGE_NAIVE: "a63159835d359da71c46aeeee36fca20fa62e3ce638d55b475731f9c4463f6b3",
    Condition.JSON: "6412d4de08c8a5ee24f93eb7d0500286884b952e17f82878c64ca33757ca49ff",
    Condition.TURTLE: "488aaeed7823b8da0669ac29e5551832c9f7c465b7307dec93337c684f0ca9fc",
}


@pytest.mark.parametrize("condition", SNAPSHOTS)
def test_formats_render_the_slices_as_before_t08b(condition):
    digest = hashlib.sha256()
    for benchmark in OPEN_BENCHMARKS:
        for question in read_slice(DATA_DIR / "slices" / f"{benchmark}.jsonl"):
            digest.update(FORMATS[condition].render(materialize(question, Variant(0, FILL_TO_40, "none"))).encode() + b"\n\0")
    assert digest.hexdigest() == SNAPSHOTS[condition]
