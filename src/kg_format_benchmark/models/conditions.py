"""The experimental conditions: what the model is given as context for a question."""

from enum import StrEnum


class Condition(StrEnum):
    """No facts at all (closed-book baseline), the subgraph serialized as text, or the subgraph as KG embeddings.

    Used in the CLI, result files and reports. Every text condition has a format in `FORMATS`;
    `KG_EMBEDDING` gives the same triples as trained soft-prompt vectors instead of text (see `kge/`).
    """

    NO_KG = "no_kg"
    EDGE_LIST = "edge_list"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"
    TURTLE = "turtle"
    KG_EMBEDDING = "kg_embedding"

    @property
    def needs_training(self) -> bool:
        """Whether the condition needs a trained artifact (the KG embedding projector) before it can run."""
        return self is Condition.KG_EMBEDDING


DEFAULT_CONDITIONS = tuple(condition for condition in Condition if not condition.needs_training)  # what `all` means
