import pytest

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import FORMATS
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.prompts import build_prompt
from kg_format_benchmark.prompts.templates import (
    KG_EMBEDDING_PLACEHOLDER,
    OPEN_ANSWER_INSTRUCTION,
    SYSTEM_PROMPT,
)

SUBGRAPH = (
    Triple("Spy Hard", "has_genre", "Action"),
    Triple("Spy Hard", "written_by", "Jason Friedberg"),
)
OPEN = OpenQuestion(id="q1", text="what genre is Spy Hard", q_entities=("Spy Hard",), subgraph=SUBGRAPH, answers=("Action",))
CHOICE = MultipleChoiceQuestion(
    id="q2",
    text="who wrote Spy Hard?",
    q_entities=("Spy Hard",),
    subgraph=SUBGRAPH,
    options={"A": "Jason Friedberg", "B": "Leslie Nielsen", "C": "Rick Friedberg", "D": "Aaron Seltzer"},
    answer="A",
)


def test_open_question_with_facts():
    prompt = build_prompt(OPEN, Condition.EDGE_LIST)
    assert prompt.system == SYSTEM_PROMPT
    assert prompt.user == (
        "Below are facts from a knowledge graph, written as an edge list of (subject, relation, object) triples.\n\n"
        "(Spy Hard, has genre, Action)\n(Spy Hard, written by, Jason Friedberg)\n\n"
        "Using these facts, answer the question.\n"
        "Question: what genre is Spy Hard\n"
        f"{OPEN_ANSWER_INSTRUCTION}"
    )


def test_no_kg_has_no_facts():
    prompt = build_prompt(OPEN, Condition.NO_KG)
    assert prompt.user == f"Answer the question from your own knowledge.\nQuestion: what genre is Spy Hard\n{OPEN_ANSWER_INSTRUCTION}"
    assert "Friedberg" not in prompt.user


def test_multiple_choice_lists_options_and_asks_for_a_letter():
    user = build_prompt(CHOICE, Condition.NO_KG).user
    assert user.endswith(
        "Question: who wrote Spy Hard?\n"
        "A) Jason Friedberg\nB) Leslie Nielsen\nC) Rick Friedberg\nD) Aaron Seltzer\n"
        "Reply with only the letter (A, B, C or D) of the correct option."
    )


def test_five_options_are_enumerated():
    five = MultipleChoiceQuestion(**{**CHOICE.__dict__, "options": {**CHOICE.options, "E": "Mel Brooks"}})
    assert build_prompt(five, Condition.JSON).user.endswith("Reply with only the letter (A, B, C, D or E) of the correct option.")


@pytest.mark.parametrize("question", [OPEN, CHOICE])
def test_conditions_differ_only_in_the_context_block(question):
    tails = {build_prompt(question, condition).user.split("Question: ", 1)[1] for condition in Condition}
    assert len(tails) == 1


@pytest.mark.parametrize("condition", FORMATS)
def test_facts_are_rendered_in_the_condition_format(condition):
    user = build_prompt(OPEN, condition).user
    assert FORMATS[condition].render(SUBGRAPH) in user
    assert f"written as {FORMATS[condition].description}." in user


def test_kg_embedding_prompt_has_a_placeholder_and_the_triples_as_soft_facts():
    prompt = build_prompt(OPEN, Condition.KG_EMBEDDING)
    assert prompt.user.count(KG_EMBEDDING_PLACEHOLDER) == 1
    assert "Friedberg" not in prompt.user
    assert prompt.soft_facts == SUBGRAPH


@pytest.mark.parametrize("condition", [Condition.NO_KG, *FORMATS])
def test_text_conditions_have_no_soft_facts(condition):
    assert build_prompt(OPEN, condition).soft_facts == ()


def test_triple_order_applies_to_every_format():
    mixed = (Triple("A", "r", "x"), Triple("B", "r", "y"), Triple("A", "s", "z"))
    question = OpenQuestion(id="q3", text="?", q_entities=("A",), subgraph=mixed, answers=("x",))
    grouped = build_prompt(question, Condition.EDGE_LIST, TripleOrder.GROUPED_BY_SUBJECT).user
    assert grouped.index("(A, s, z)") < grouped.index("(B, r, y)")
    as_built = build_prompt(question, Condition.EDGE_LIST).user
    assert as_built.index("(B, r, y)") < as_built.index("(A, s, z)")
    assert build_prompt(question, Condition.KG_EMBEDDING, TripleOrder.GROUPED_BY_SUBJECT).soft_facts == (
        mixed[0], mixed[2], mixed[1]
    )
