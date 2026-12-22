import pytest

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import FORMATS, MissingTemplateError
from kg_format_benchmark.models.formats.verbalization import TemplateKind
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.prompts import build_prompt
from kg_format_benchmark.prompts.templates import (
    OPEN_ANSWER_INSTRUCTION,
    SYSTEM_PROMPT,
)

SUBGRAPH = (
    Triple("Spy Hard", "has_genre", "Action"),
    Triple("Spy Hard", "written_by", "Jason Friedberg"),
)
OPEN = OpenQuestion(id="q1", text="what genre is Spy Hard", q_entities=("Spy Hard",), evidence=SUBGRAPH, answers=("Action",))
CHOICE = MultipleChoiceQuestion(
    id="q2",
    text="who wrote Spy Hard?",
    q_entities=("Spy Hard",),
    evidence=SUBGRAPH,
    options={"A": "Jason Friedberg", "B": "Leslie Nielsen", "C": "Rick Friedberg", "D": "Aaron Seltzer"},
    answer="A",
)
TEMPLATES = {
    "has_genre": {TemplateKind.PLAIN: "{head} has the genre {tail}."},
    "written_by": {TemplateKind.PLAIN: "{head} was written by {tail}."},
}


def prompt_for(question, condition, order=TripleOrder.AS_BUILT):
    """The prompt of a question that shows its evidence triples."""
    return build_prompt(question, condition, order, question.evidence, seed=0, templates=TEMPLATES)


def test_open_question_with_facts():
    prompt = prompt_for(OPEN, Condition.EDGE_LIST)
    assert prompt.system == SYSTEM_PROMPT
    assert prompt.user == (
        "Below are facts from a knowledge graph, written as an edge list of (subject, relation, object) triples.\n\n"
        "(Spy Hard, has genre, Action)\n(Spy Hard, written by, Jason Friedberg)\n\n"
        "Using these facts, answer the question.\n"
        "Question: what genre is Spy Hard\n"
        f"{OPEN_ANSWER_INSTRUCTION}"
    )


def test_no_kg_has_no_facts():
    prompt = prompt_for(OPEN, Condition.NO_KG)
    assert (
        prompt.user
        == f"Answer the question from your own knowledge.\nQuestion: what genre is Spy Hard\n{OPEN_ANSWER_INSTRUCTION}"
    )
    assert "Friedberg" not in prompt.user


def test_multiple_choice_lists_options_and_asks_for_a_letter():
    user = prompt_for(CHOICE, Condition.NO_KG).user
    assert user.endswith(
        "Question: who wrote Spy Hard?\n"
        "A) Jason Friedberg\nB) Leslie Nielsen\nC) Rick Friedberg\nD) Aaron Seltzer\n"
        "Reply with only the letter (A, B, C or D) of the correct option."
    )


def test_five_options_are_enumerated():
    five = MultipleChoiceQuestion(**{**CHOICE.__dict__, "options": {**CHOICE.options, "E": "Mel Brooks"}})
    assert prompt_for(five, Condition.JSON).user.endswith("Reply with only the letter (A, B, C, D or E) of the correct option.")


@pytest.mark.parametrize("question", [OPEN, CHOICE])
def test_conditions_differ_only_in_the_context_block(question):
    tails = {prompt_for(question, condition).user.split("Question: ", 1)[1] for condition in Condition}
    assert len(tails) == 1


@pytest.mark.parametrize("condition", FORMATS)
def test_facts_are_rendered_in_the_condition_format(condition):
    user = prompt_for(OPEN, condition).user
    assert FORMATS[condition].render(SUBGRAPH) in user
    assert f"written as {FORMATS[condition].description}." in user


def test_natural_language_prompt_uses_the_benchmark_templates():
    user = prompt_for(OPEN, Condition.NATURAL_LANGUAGE).user
    assert "Spy Hard has the genre Action. Spy Hard was written by Jason Friedberg." in user
    assert "written as natural-language sentences." in user


def test_natural_language_prompt_without_templates_fails():
    with pytest.raises(MissingTemplateError):
        build_prompt(OPEN, Condition.NATURAL_LANGUAGE, TripleOrder.AS_BUILT, SUBGRAPH, seed=0)


def test_triple_order_applies_to_every_format():
    mixed = (Triple("A", "r", "x"), Triple("B", "r", "y"), Triple("A", "s", "z"))
    question = OpenQuestion(id="q3", text="?", q_entities=("A",), evidence=mixed, answers=("x",))
    grouped = prompt_for(question, Condition.EDGE_LIST, TripleOrder.GROUPED_BY_SUBJECT).user
    first_a, second_a = sorted((grouped.index("(A, r, x)"), grouped.index("(A, s, z)")))
    assert not first_a < grouped.index("(B, r, y)") < second_a
    as_built = prompt_for(question, Condition.EDGE_LIST).user
    assert as_built.index("(B, r, y)") < as_built.index("(A, s, z)")


def test_the_prompt_shows_the_given_triples_not_the_whole_question():
    question = OpenQuestion(
        id="q4", text="?", q_entities=(), evidence=SUBGRAPH, distractor_pool=(Triple("X", "r", "Y"),), answers=("x",)
    )
    user = build_prompt(question, Condition.EDGE_LIST, TripleOrder.AS_BUILT, SUBGRAPH[1:], seed=0).user
    assert "Jason Friedberg" in user and "Action" not in user and "(X, r, Y)" not in user
