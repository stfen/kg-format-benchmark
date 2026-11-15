import re
from collections.abc import Sequence

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.base import Format
from kg_format_benchmark.models.formats.utils import group_by_subject
from kg_format_benchmark.models.types import Triple

PREFIX_NAME = "ex"  # every IRI is written as `ex:Name`


class Turtle(Format):
    """RDF Turtle grouped by subject; every name becomes an `ex:` prefixed IRI."""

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
                f"{_iri(relation)} " + ", ".join(_iri(tail) for tail in tails) for relation, tails in relations.items()
            )
            lines.append(f"{_iri(head)} {body} .")
        return "\n".join(lines)


def _iri(name: str) -> str:
    """Turn a name into a prefixed IRI: runs of non-word characters become '_', e.g. "Hooker's" -> 'ex:Hooker_s'."""
    return f"{PREFIX_NAME}:" + (re.sub(r"\W+", "_", name).strip("_") or "_")
