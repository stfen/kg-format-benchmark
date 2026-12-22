import pytest

from kg_format_benchmark.models.formats.turtle import local_name
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.scoring import Score, parse, score
from kg_format_benchmark.scoring.choices import extract_choice
from kg_format_benchmark.scoring.normalize import normalize
from kg_format_benchmark.scoring.open_answers import (
    gold_forms,
    parse_entities,
    score_entities,
)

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
    choice_question = MultipleChoiceQuestion(id="q2", text="?", q_entities=(), subgraph=SUBGRAPH, options=OPTIONS, answer="B")
    assert parse("ex:Comedy | Drama", open_question) == ("comedy", "drama")
    assert parse("", open_question) == ()
    assert parse("B) Marie Pasteur", choice_question) == ("B",)
    assert parse("I don't know", choice_question) == ()


def test_comma_separated_reply_is_split_when_it_is_not_a_known_answer():
    assert parse_entities("Syria, Algeria, Egypt") == ["syria", "algeria", "egypt"]
    assert score_entities("Syria, Algeria", ["Algeria", "Syria"]) == Score(1.0, 1.0)


def test_comma_in_a_correct_name_is_kept():
    assert score_entities("Washington, D.C.", ["Washington, D.C."]) == Score(1.0, 1.0)


def test_separator_wins_over_commas():
    assert parse_entities("Washington, D.C. | Paris") == ["washington d c", "paris"]


def test_alias_counts_as_the_gold_answer():
    aliases = {"United States": ("USA", "United States of America")}
    assert score_entities("USA", ["United States"]) == Score(0.0, 0.0)
    assert score_entities("USA", ["United States"], aliases) == Score(1.0, 1.0)


def test_several_names_of_one_answer_count_once():
    aliases = {"United States": ("USA",)}
    result = score_entities("USA | United States | Canada", ["United States"], aliases)
    assert result.hits_at_1 == 1.0
    assert result.f1 == pytest.approx(2 * 0.5 * 1.0 / 1.5)  # {us, canada} vs {us}


def test_gold_forms_map_aliases_to_their_answer():
    assert gold_forms(["The Matrix"], {"The Matrix": ("Matrix (film)", "")}) == {"matrix": "matrix", "matrix film": "matrix"}


def test_score_and_parse_accept_aliases():
    question = OpenQuestion(id="q1", text="?", q_entities=(), subgraph=SUBGRAPH, answers=("United States",))
    aliases = {"United States": ("USA",)}
    assert score("USA", question) == Score(0.0, 0.0)
    assert score("USA", question, aliases) == Score(1.0, 1.0)
    assert parse("USA", question, aliases) == ("usa",)


def test_turtle_escapes_are_normalized_away():
    assert normalize(r"ex:Hooker\'s") == normalize("Hooker's")
    assert normalize(r"ex:U\.S\.") == normalize("U.S.")


@pytest.mark.parametrize("name", ['Say "hi"', "Star Wars: Episode IV", "100% Pure", "Łódź \u2013 Kraków"])
def test_names_round_trip_through_turtle_local_names(name):
    assert normalize(f"ex:{local_name(name)}") == normalize(name)
