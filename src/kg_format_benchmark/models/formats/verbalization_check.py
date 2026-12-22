"""Check a benchmark's templates against every triple a subgraph variant can show (`kgfb verbalization check`).

A variant shows evidence and distractor-pool triples only, so checking all of them covers every prompt. The
rules are the verbalizer's (`.github/agents/verbalizer.agent.md`) plus D10.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from kg_format_benchmark.models.formats.verbalization import (
    PLACEHOLDER,
    PLACEHOLDERS,
    MissingTemplateError,
    RelationTemplates,
    TemplateKind,
    sentence,
    template_kind,
)
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.types import Triple

NAME_PLACEHOLDERS = ("head", "tail")
TEXT_BEFORE_NAME = " ("  # a name follows the start of the template or one of these
TEXT_AFTER_NAME = " .,;)"  # a name is followed by the end of the template or one of these


@dataclass(frozen=True)
class CheckReport:
    """What `check_templates` found: problems (each one fails the check) and templates no triple uses (info only)."""

    relations: int  # distinct relations of the triples
    triples: int  # distinct triples rendered
    problems: tuple[str, ...]
    unused: tuple[str, ...]


def question_triples(questions: Iterable[Question]) -> list[Triple]:
    """Every distinct triple of the questions' evidence and distractor pools, in first-seen order."""
    return list(dict.fromkeys(triple for question in questions for triple in (*question.evidence, *question.distractor_pool)))


def check_templates(templates: RelationTemplates, triples: Iterable[Triple]) -> CheckReport:
    """Check that every triple renders: its relation and time form have a template, and each such template is valid.

    A problem is a triple with only one time field, a missing relation or template, a template that does not
    insert each of its placeholders exactly once (`{head}`, `{tail}`, plus `{start}`/`{end}` or `{time}`), glues
    text onto a name, is not one sentence ending in '.', or a rendered sentence without a name or time verbatim.
    """
    unique = list(dict.fromkeys(triples))
    needed: defaultdict[str, set[TemplateKind]] = defaultdict(lambda: {TemplateKind.PLAIN})
    problems: list[str] = []
    renderable: list[Triple] = []
    for triple in unique:
        try:
            kind = template_kind(triple)
        except MissingTemplateError as error:
            problems.append(str(error))
            continue
        needed[triple.relation].add(kind)
        renderable.append(triple)
    broken: set[str] = set()
    for relation, kinds in needed.items():
        relation_problems = _relation_problems(relation, templates.get(relation), kinds)
        if relation_problems:
            broken.add(relation)
            problems += relation_problems
    rendered = [triple for triple in renderable if triple.relation not in broken]
    problems += [problem for triple in rendered if (problem := _rendering_problem(triple, templates))]
    unused = tuple(relation for relation in templates if relation not in needed)
    return CheckReport(len(needed), len(rendered), tuple(problems), unused)


def _relation_problems(relation: str, entry: Mapping[TemplateKind, str] | None, needed: set[TemplateKind]) -> list[str]:
    """Problems of one relation's templates: missing ones (of the `needed` kinds) and invalid ones (of every kind)."""
    if entry is None:
        return [f"missing relation {relation!r}"]
    problems = [f"{relation!r}: missing {kind.value}" for kind in TemplateKind if kind in needed and kind not in entry]
    for kind, template in entry.items():
        problems += [f"{relation!r} {kind.value}: {problem}: {template!r}" for problem in template_problems(kind, template)]
    return problems


def template_problems(kind: TemplateKind, template: str) -> list[str]:
    """Why one template is invalid (empty if it is valid)."""
    counts = Counter(PLACEHOLDER.findall(template))
    problems = [f"{{{name}}} appears {counts[name]} times" for name in sorted(PLACEHOLDERS[kind]) if counts[name] != 1]
    problems += [f"unknown placeholder {{{name}}}" for name in sorted(set(counts) - PLACEHOLDERS[kind])]
    if set("{}") & set(PLACEHOLDER.sub("", template)):
        problems.append("stray brace")
    problems += [f"text glued onto {{{name}}}" for name in NAME_PLACEHOLDERS if _glued(template, name)]
    if not template.endswith("."):
        problems.append("does not end with '.'")
    if ". " in template or "\n" in template:
        problems.append("more than one sentence")
    return problems


def _glued(template: str, name: str) -> bool:
    """Whether a `{name}` placeholder touches text, e.g. an article or a possessive, so the name is not verbatim."""
    for match in re.finditer(re.escape(f"{{{name}}}"), template):
        before = template[match.start() - 1] if match.start() > 0 else " "
        after = template[match.end()] if match.end() < len(template) else " "
        if before not in TEXT_BEFORE_NAME or after not in TEXT_AFTER_NAME:
            return True
    return False


def _rendering_problem(triple: Triple, templates: RelationTemplates) -> str | None:
    """Why the triple's sentence lacks one of its names or times verbatim, or None if it has them all."""
    rendered = sentence(triple, templates)
    missing = [value for value in (triple.head, triple.tail, triple.start, triple.end) if value and value not in rendered]
    return f"{triple}: {missing} not verbatim in {rendered!r}" if missing else None
