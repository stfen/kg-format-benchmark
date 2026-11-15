"""Serializers that render the same list of triples as different text formats.

To add a format: add a `FormatName` member, subclass `Format` in its own module and register
an instance in `FORMATS`.
"""

from kg_format_benchmark.models.formats.base import Format, FormatName
from kg_format_benchmark.models.formats.edge_list import EdgeList
from kg_format_benchmark.models.formats.json_format import Json
from kg_format_benchmark.models.formats.natural_language import NaturalLanguage
from kg_format_benchmark.models.formats.turtle import Turtle
from kg_format_benchmark.models.formats.utils import group_by_subject, relation_label

FORMATS: dict[FormatName, Format] = {
    FormatName.EDGE_LIST: EdgeList(),
    FormatName.NATURAL_LANGUAGE: NaturalLanguage(),
    FormatName.JSON: Json(),
    FormatName.TURTLE: Turtle(),
}

__all__ = [
    "FORMATS",
    "EdgeList",
    "Format",
    "FormatName",
    "Json",
    "NaturalLanguage",
    "Turtle",
    "group_by_subject",
    "relation_label",
]
