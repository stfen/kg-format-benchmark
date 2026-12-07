"""Serializers that render the same list of triples as different text formats.

To add a format: add a `Condition` member, subclass `Format` in its own module and register
an instance in `FORMATS`. `Condition.NO_KG` (no facts) and `Condition.KG_EMBEDDING` (vectors, not
text) are the only conditions without a format.
"""

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.edge_list import EdgeList
from kg_format_benchmark.models.formats.json_format import Json
from kg_format_benchmark.models.formats.natural_language import NaturalLanguage
from kg_format_benchmark.models.formats.turtle import Turtle
from kg_format_benchmark.models.formats.utils import group_by_subject, relation_label

FORMATS: dict[Condition, Format] = {
    Condition.EDGE_LIST: EdgeList(),
    Condition.NATURAL_LANGUAGE: NaturalLanguage(),
    Condition.JSON: Json(),
    Condition.TURTLE: Turtle(),
}

__all__ = [
    "FORMATS",
    "EdgeList",
    "Format",
    "Json",
    "NaturalLanguage",
    "Turtle",
    "group_by_subject",
    "relation_label",
]
