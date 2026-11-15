import json
from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import group_by_subject
from kg_format_benchmark.models.types import Triple


class Json(Format):
    """`{subject: {relation: object | [objects]}}`, grouped by subject."""

    name = Condition.JSON
    description = "JSON"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write triples as a JSON object keyed by subject, then by relation label.

        A relation with a single tail maps to that string, one with several tails to a list.
        Non-ASCII characters are kept as they are.
        """
        data = {
            head: {relation: tails[0] if len(tails) == 1 else tails for relation, tails in relations.items()}
            for head, relations in group_by_subject(triples).items()
        }
        return json.dumps(data, ensure_ascii=False, indent=1)
