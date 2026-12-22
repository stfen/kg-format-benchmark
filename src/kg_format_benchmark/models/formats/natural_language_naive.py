from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import relation_label, time_phrase
from kg_format_benchmark.models.types import Triple


class NaturalLanguageNaive(Format):
    """Naive template verbalization: one `subject relation object [time].` sentence per triple (phase 2's `natural_language`)."""

    name = Condition.NATURAL_LANGUAGE_NAIVE
    description = "natural-language sentences"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write each triple as a sentence `head relation label tail[ from 1876 to 1878].` and join them with spaces."""
        return " ".join(_sentence(triple) for triple in triples)


def _sentence(triple: Triple) -> str:
    """One sentence; the time phrase, if any, goes at the end."""
    words = [triple.head, relation_label(triple.relation), triple.tail]
    if triple.is_temporal:
        words.append(time_phrase(triple))
    return " ".join(words) + "."
