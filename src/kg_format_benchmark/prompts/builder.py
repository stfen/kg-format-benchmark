"""Assemble the prompt for one question under one condition."""

from collections.abc import Sequence
from dataclasses import dataclass

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import FORMATS
from kg_format_benchmark.models.ordering import TripleOrder, order_triples
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.prompts.templates import (
    CHOICE_ANSWER_INSTRUCTION,
    FACTS_INSTRUCTION,
    KG_EMBEDDING_DESCRIPTION,
    KG_EMBEDDING_PLACEHOLDER,
    NO_FACTS_INSTRUCTION,
    OPEN_ANSWER_INSTRUCTION,
    OPTION_LINE,
    QUESTION_LINE,
    SYSTEM_PROMPT,
)


@dataclass(frozen=True)
class Prompt:
    """The two chat messages sent to the model; how they are combined is up to the model backend.

    `soft_facts` is set only for the KG embedding condition: the triples the backend encodes as vectors
    in place of `KG_EMBEDDING_PLACEHOLDER` in `user`.
    """

    system: str
    user: str
    soft_facts: tuple[Triple, ...] = ()


def build_prompt(question: Question, condition: Condition, order: TripleOrder = TripleOrder.AS_BUILT) -> Prompt:
    """Build the prompt for a question: context instruction, question, options (if any), answer instruction.

    Only the context instruction depends on the condition: no facts for `NO_KG`, the placeholder for
    the embedded facts for `KG_EMBEDDING`, otherwise the question's subgraph rendered in that condition's
    format. Every condition sees the subgraph in the same `order`.
    """
    triples = order_triples(question.subgraph, order)
    lines = [
        _context_instruction(triples, condition),
        QUESTION_LINE.format(text=question.text),
        *_option_lines(question),
        _answer_instruction(question),
    ]
    soft_facts = triples if condition is Condition.KG_EMBEDDING else ()
    return Prompt(system=SYSTEM_PROMPT, user="\n".join(lines), soft_facts=soft_facts)


def _context_instruction(triples: Sequence[Triple], condition: Condition) -> str:
    """The facts block introducing the rendered subgraph, or the closed-book instruction for `NO_KG`."""
    if condition is Condition.NO_KG:
        return NO_FACTS_INSTRUCTION
    if condition is Condition.KG_EMBEDDING:
        return FACTS_INSTRUCTION.format(description=KG_EMBEDDING_DESCRIPTION, facts=KG_EMBEDDING_PLACEHOLDER)
    chosen_format = FORMATS[condition]
    return FACTS_INSTRUCTION.format(description=chosen_format.description, facts=chosen_format.render(triples))


def _option_lines(question: Question) -> list[str]:
    """One `A) option text` line per option for multiple-choice questions, none for open questions."""
    if not isinstance(question, MultipleChoiceQuestion):
        return []
    return [OPTION_LINE.format(letter=letter, text=text) for letter, text in question.options.items()]


def _answer_instruction(question: Question) -> str:
    """How the model should reply: an entity list for open questions, an option letter for multiple choice."""
    if not isinstance(question, MultipleChoiceQuestion):
        return OPEN_ANSWER_INSTRUCTION
    return CHOICE_ANSWER_INSTRUCTION.format(letters=_enumerate_letters(list(question.options)))


def _enumerate_letters(letters: Sequence[str]) -> str:
    """Write letters as an English list: ['A', 'B', 'C'] -> 'A, B or C'."""
    if len(letters) == 1:
        return letters[0]
    return f"{', '.join(letters[:-1])} or {letters[-1]}"
