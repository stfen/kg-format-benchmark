"""Serializers that render the same list of triples as different text formats.

To add a format: add a `Condition` member, subclass `Format` in its own module and register
an instance in `FORMATS`. `Condition.NO_KG` is the only condition without a format.
`NATURAL_LANGUAGE` also needs its benchmark's relation templates, so it is built by `format_for`.
"""

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.edge_list import EdgeList
from kg_format_benchmark.models.formats.json_format import Json
from kg_format_benchmark.models.formats.natural_language import NaturalLanguage
from kg_format_benchmark.models.formats.natural_language_naive import NaturalLanguageNaive
from kg_format_benchmark.models.formats.turtle import Turtle
from kg_format_benchmark.models.formats.utils import group_by_subject, relation_label
from kg_format_benchmark.models.formats.verbalization import MissingTemplateError, RelationTemplates

FORMATS: dict[Condition, Format] = {  # the formats that need nothing but the triples
    Condition.EDGE_LIST: EdgeList(),
    Condition.NATURAL_LANGUAGE_NAIVE: NaturalLanguageNaive(),
    Condition.JSON: Json(),
    Condition.TURTLE: Turtle(),
}


def format_for(condition: Condition, templates: RelationTemplates | None = None) -> Format:
    """The format of a condition other than `NO_KG`; `NATURAL_LANGUAGE` is built from `templates` and fails without them."""
    if condition is not Condition.NATURAL_LANGUAGE:
        return FORMATS[condition]
    if templates is None:
        raise MissingTemplateError("natural_language needs the benchmark's relation templates")
    return NaturalLanguage(templates)


__all__ = [
    "FORMATS",
    "EdgeList",
    "Format",
    "Json",
    "MissingTemplateError",
    "NaturalLanguage",
    "NaturalLanguageNaive",
    "RelationTemplates",
    "Turtle",
    "format_for",
    "group_by_subject",
    "relation_label",
]
