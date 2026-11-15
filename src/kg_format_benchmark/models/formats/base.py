"""Base class of the KG serialization formats."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.types import Triple


class Format(ABC):
    """Renders a list of triples as the text block put into the prompt.

    Subclasses only decide how facts are written; transformations that should apply to every
    format equally (entity renaming, shuffling, noise) belong upstream, on the triples.
    """

    name: ClassVar[Condition]  # the condition this format is used in
    description: ClassVar[str]  # how the prompt refers to the format, e.g. "written as {description}"

    @abstractmethod
    def render(self, triples: Sequence[Triple]) -> str:
        """Render triples as a text block for the prompt."""
        raise NotImplementedError

