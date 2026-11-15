import pytest

from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.scoring import Score, parse, score
from kg_format_benchmark.scoring.choices import extract_choice
from kg_format_benchmark.scoring.normalize import normalize
from kg_format_benchmark.scoring.open_answers import parse_entities, score_entities

OPTIONS = {"A": "Jean-Joseph Pasteur", "B": "Marie Pasteur", "C": "Jeanne Pasteur", "D": "None"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The Matrix", "matrix"),
        ("Hooker's", "hooker s"),
        ("Hooker_s", "hooker s"),
        ("  A   Beautiful Mind ", "beautiful mind"),
        ("Theatre", "theatre"),
        ("ex:Comedy", "comedy"),  # Turtle prefix copied from the facts
        ("Ex:University_of_Delaware", "university of delaware"),
        ("Complex:Name", "complex name"),  # only the Turtle prefix is dropped
        ("...", ""),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_parse_entities_drops_empty_parts():
    assert parse_entities("Comedy | | Drama |") == ["comedy", "drama"]


def test_score_entities_partial():
    assert score_entities("comedy | drama", ["Action", "Comedy"]) == Score(1.0, 0.5)


def test_score_entities_first_answer_wrong():
    result = score_entities("Drama | Action | Comedy", ["Action", "Comedy"])
    assert result.hits_at_1 == 0.0
    assert result.f1 == pytest.approx(0.8)


def test_score_entities_duplicates_count_once_for_f1():
    assert score_entities("Action | action", ["Action"]) == Score(1.0, 1.0)


def test_score_entities_turtle_prefixed_reply():
    assert score_entities("ex:Family | ex:Comedy", ["Comedy", "Family"]) == Score(1.0, 1.0)


def test_score_entities_empty_reply():
    assert score_entities("", ["Action"]) == Score(0.0, 0.0)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("A", "A"),
        ("A)", "A"),
        ("B) Marie Pasteur", "B"),
        ("The correct answer is C) Jeanne Pasteur.", "C"),
        ("**C**", "C"),
        ("B.", "B"),
        ("The answer is b.", "B"),
        ("A good guess would be B) Marie Pasteur", "B"),
        ("A protein that binds DNA", None),  # leading article, not option A
        ("Marie Pasteur", "B"),  # option text without the letter
        ("none", "D"),
        ("Louis Pasteur", None),
        ("E", None),  # not an option letter
    ],
)
def test_extract_choice(reply, expected):
    assert extract_choice(reply, OPTIONS) == expected


SUBGRAPH = (Triple("a", "r", "b"),)


def test_score_open_question():
    question = OpenQuestion(id="q1", text="?", q_entities=(), subgraph=SUBGRAPH, answers=("Comedy",))
    assert score("Comedy", question) == Score(1.0, 1.0)


def test_score_multiple_choice_question():
    question = MultipleChoiceQuestion(id="q2", text="?", q_entities=(), subgraph=SUBGRAPH, options=OPTIONS, answer="B")
    assert score("B) Marie Pasteur", question) == Score(1.0, 1.0)
    assert score("A", question) == Score(0.0, 0.0)


def test_parse_reports_what_the_scorer_read():
    open_question = OpenQuestion(id="q1", text="?", q_entities=(), subgraph=SUBGRAPH, answers=("Comedy",))
    choice_question = MultipleChoiceQuestion(
        id="q2", text="?", q_entities=(), subgraph=SUBGRAPH, options=OPTIONS, answer="B"
    )
    assert parse("ex:Comedy | Drama", open_question) == ("comedy", "drama")
    assert parse("", open_question) == ()
    assert parse("B) Marie Pasteur", choice_question) == ("B",)
    assert parse("I don't know", choice_question) == ()
