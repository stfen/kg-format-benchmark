from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.verbalization import RelationTemplates, sentence
from kg_format_benchmark.models.types import Triple


class NaturalLanguage(Format):
    """One fluent sentence per triple from its relation's reviewed template (D7); built per benchmark with its templates."""

    name = Condition.NATURAL_LANGUAGE
    description = "natural-language sentences"

    def __init__(self, templates: RelationTemplates):
        """Create the format for one benchmark; `templates` maps each of its relations to its sentence templates."""
        self.templates = templates

    def render(self, triples: Sequence[Triple]) -> str:
        """Write each triple as its template's sentence, in the given order, joined with spaces.

        A relation (or time form) without a template raises `MissingTemplateError`; there is no fallback wording.
        """
        return " ".join(sentence(triple, self.templates) for triple in triples)
