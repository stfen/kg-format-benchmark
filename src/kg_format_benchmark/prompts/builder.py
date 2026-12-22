"""Assemble the prompt for one question under one condition."""

from collections.abc import Sequence
from dataclasses import dataclass

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats import RelationTemplates, format_for
from kg_format_benchmark.models.ordering import TripleOrder, order_triples
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.prompts.templates import (
    CHOICE_ANSWER_INSTRUCTION,
    FACTS_INSTRUCTION,
    NO_FACTS_INSTRUCTION,
    OPEN_ANSWER_INSTRUCTION,
    OPTION_LINE,
    QUESTION_LINE,
    SYSTEM_PROMPT,
)


@dataclass(frozen=True)
class Prompt:
    """The two chat messages sent to the model; how they are combined is up to the model backend."""

    system: str
    user: str


def build_prompt(
    question: Question,
    condition: Condition,
    order: TripleOrder,
    triples: Sequence[Triple],
    seed: int,
    templates: RelationTemplates | None = None,
) -> Prompt:
    """Build the prompt for a question: context instruction, question, options (if any), answer instruction.

    Only the context instruction depends on the condition: no facts for `NO_KG`, otherwise `triples`
    (a subgraph variant of the question, from `models.variants.materialize`) rendered in that
    condition's format. Every condition sees the triples in the same `order` (`seed` is the variant's).
    `templates` are the question's benchmark's relation templates, needed by `NATURAL_LANGUAGE` only.
    """
    lines = [
        _context_instruction(order_triples(triples, order, seed, question.id), condition, templates),
        QUESTION_LINE.format(text=question.text),
        *_option_lines(question),
        _answer_instruction(question),
    ]
    return Prompt(system=SYSTEM_PROMPT, user="\n".join(lines))


def _context_instruction(triples: Sequence[Triple], condition: Condition, templates: RelationTemplates | None) -> str:
    """The facts block introducing the rendered subgraph, or the closed-book instruction for `NO_KG`."""
    if condition is Condition.NO_KG:
        return NO_FACTS_INSTRUCTION
    chosen_format = format_for(condition, templates)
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
