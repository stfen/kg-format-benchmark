import json
from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import group_by_subject, time_fields
from kg_format_benchmark.models.types import Triple


class Json(Format):
    """`{subject: {relation: object | [objects]}}`, grouped by subject."""

    name = Condition.JSON
    description = "JSON"

    def render(self, triples: Sequence[Triple]) -> str:
        """Write triples as a JSON object keyed by subject, then by relation label.

        A relation with a single tail maps to that value, one with several tails to a list.
        A tail is a string, or `{"object": tail, "start": .., "end": ..}` (`"time"` for a point)
        for a temporal fact. Non-ASCII characters are kept as they are.
        """
        data = {
            head: {relation: _values(facts) for relation, facts in relations.items()}
            for head, relations in group_by_subject(triples).items()
        }
        return json.dumps(data, ensure_ascii=False, indent=1)


def _values(facts: Sequence[Triple]) -> str | dict[str, str] | list[str | dict[str, str]]:
    """The JSON value of one relation: its single tail, or the list of its tails."""
    values = [_value(triple) for triple in facts]
    return values[0] if len(values) == 1 else values


def _value(triple: Triple) -> str | dict[str, str]:
    """The JSON value of one tail: the bare name, or an object with its time."""
    return {"object": triple.tail, **time_fields(triple)} if triple.is_temporal else triple.tail
