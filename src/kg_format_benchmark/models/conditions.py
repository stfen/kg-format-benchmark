"""The experimental conditions: what the model is given as context for a question."""

from enum import StrEnum


class Condition(StrEnum):
    """No facts at all (closed-book baseline), or the question's subgraph serialized in one format.

    Used in the CLI, result files and reports. Every member except `NO_KG` has a format in `FORMATS`.
    """

    NO_KG = "no_kg"
    EDGE_LIST = "edge_list"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"
    TURTLE = "turtle"
