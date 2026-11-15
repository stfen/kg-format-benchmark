"""Base class and names of the KG serialization formats."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import StrEnum
from typing import ClassVar

from kg_format_benchmark.models.types import Triple


class FormatName(StrEnum):
    """Stable identifiers of the formats, used in the CLI, result files and reports."""

    EDGE_LIST = "edge_list"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"
    TURTLE = "turtle"


class Format(ABC):
    """Renders a list of triples as the text block put into the prompt.

    Subclasses only decide how facts are written; transformations that should apply to every
    format equally (entity renaming, shuffling, noise) belong upstream, on the triples.
    """

    name: ClassVar[FormatName]
    description: ClassVar[str]  # how the prompt refers to the format, e.g. "written as {description}"

    @abstractmethod
    def render(self, triples: Sequence[Triple]) -> str:
        """Render triples as a text block for the prompt."""
        raise NotImplementedError

