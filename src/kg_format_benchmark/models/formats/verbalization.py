"""Per-relation sentence templates of the `natural_language` condition (`data/verbalization/<benchmark>.yaml`, D7, D10).

A file maps each relation to its templates; `examples:` and `notes:` are for reviewers and are not read:

    place of birth:
      template: "{head} was born in {tail}."
    position held:                                   # temporal benchmarks add the timed forms
      template: "{head} holds the position {tail}."
      template_time: "{head} held the position {tail} from {start} to {end}."
      template_point: "{head} held the position {tail} in {time}."
"""

import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

import yaml

from kg_format_benchmark.models.formats.utils import time_fields
from kg_format_benchmark.models.types import Triple

PLACEHOLDER = re.compile(r"\{(\w+)\}")


class TemplateKind(StrEnum):
    """Which template of a relation a triple uses, by its time fields (D10 a); the value is the YAML key."""

    PLAIN = "template"  # no time
    INTERVAL = "template_time"  # start != end
    POINT = "template_point"  # start == end


PLACEHOLDERS: dict[TemplateKind, frozenset[str]] = {
    TemplateKind.PLAIN: frozenset({"head", "tail"}),
    TemplateKind.INTERVAL: frozenset({"head", "tail", "start", "end"}),
    TemplateKind.POINT: frozenset({"head", "tail", "time"}),
}

type RelationTemplates = Mapping[str, Mapping[TemplateKind, str]]  # relation -> kind -> template


class MissingTemplateError(ValueError):
    """A triple cannot be verbalized: its relation, or the template for its time fields, is missing."""


def verbalization_path(verbalization_dir: Path, benchmark: str) -> Path:
    """Where a benchmark's template file lives."""
    return verbalization_dir / f"{benchmark}.yaml"


def read_templates(path: Path) -> dict[str, dict[TemplateKind, str]]:
    """Relation -> its templates from a template file; other keys of an entry (`examples`, `notes`) are skipped."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    templates: dict[str, dict[TemplateKind, str]] = {}
    for relation, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry of {relation!r} is not a mapping")
        templates[str(relation)] = {TemplateKind(key): str(text) for key, text in entry.items() if key in set(TemplateKind)}
    return templates


def template_kind(triple: Triple) -> TemplateKind:
    """The template a triple uses (D10 a); a triple with only one of `start` / `end` raises `MissingTemplateError`."""
    if not triple.is_temporal:
        return TemplateKind.PLAIN
    if triple.start is None or triple.end is None:
        raise MissingTemplateError(f"{triple}: only one time field, no template fits it")
    return TemplateKind.POINT if triple.start == triple.end else TemplateKind.INTERVAL


def sentence(triple: Triple, templates: RelationTemplates) -> str:
    """The triple as one sentence from its relation's template, with every name and time inserted verbatim."""
    kind = template_kind(triple)
    template = templates.get(triple.relation, {}).get(kind)
    if template is None:
        raise MissingTemplateError(f"no {kind.value} for relation {triple.relation!r}")
    return fill(template, {"head": triple.head, "tail": triple.tail, **time_fields(triple)})


def fill(template: str, values: Mapping[str, str]) -> str:
    """Replace each `{placeholder}` by its value; a value ending in '.' right before the final '.' drops that '.' (D10 b)."""
    names = PLACEHOLDER.findall(template)
    if names and template.endswith(f"{{{names[-1]}}}.") and values[names[-1]].endswith("."):
        template = template[:-1]
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)
