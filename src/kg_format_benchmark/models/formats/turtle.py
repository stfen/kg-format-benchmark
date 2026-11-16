import re
from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import group_by_subject, time_fields
from kg_format_benchmark.models.types import Triple

PREFIX_NAME = "ex"  # every IRI is written as `ex:Name`


class Turtle(Format):
    """RDF Turtle grouped by subject; every name becomes an `ex:` prefixed IRI.

    The time of a temporal fact is a Turtle 1.2 annotation on that triple:
    `ex:A ex:r ex:B {| ex:start "1876" ; ex:end "1878" |}` (`ex:time` for a point).
    """

    name = Condition.TURTLE
    description = "RDF Turtle"

    def __init__(self, prefix: str = "http://example.org/"):
        """Create the format; `prefix` is the namespace IRI that `ex:` is bound to."""
        self.prefix = prefix

    def render(self, triples: Sequence[Triple]) -> str:
        """Write triples as Turtle: one statement per subject, `;` between relations, `,` between tails."""
        lines = [f"@prefix {PREFIX_NAME}: <{self.prefix}> ."]
        for head, relations in group_by_subject(triples).items():
            body = " ;\n    ".join(
                f"{_iri(relation)} " + ", ".join(_object(triple) for triple in facts) for relation, facts in relations.items()
            )
            lines.append(f"{_iri(head)} {body} .")
        return "\n".join(lines)


def _object(triple: Triple) -> str:
    """The object IRI, followed by an annotation with the fact's time if it has one."""
    if not triple.is_temporal:
        return _iri(triple.tail)
    annotation = " ; ".join(f'{PREFIX_NAME}:{key} "{value}"' for key, value in time_fields(triple).items())
    return f"{_iri(triple.tail)} {{| {annotation} |}}"


def _iri(name: str) -> str:
    """Turn a name into a prefixed IRI: runs of non-word characters become '_', e.g. "Hooker's" -> 'ex:Hooker_s'."""
    return f"{PREFIX_NAME}:" + (re.sub(r"\W+", "_", name).strip("_") or "_")
