from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import relation_label
from kg_format_benchmark.models.types import Triple


class NaturalLanguage(Format):
    """Naive template verbalization: one `subject relation object.` sentence per triple."""

    name = Condition.NATURAL_LANGUAGE
    description = "natural-language sentences"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write each triple as a sentence `head relation label tail.` and join them with spaces."""
        return " ".join(f"{head} {relation_label(relation)} {tail}." for head, relation, tail in triples)
