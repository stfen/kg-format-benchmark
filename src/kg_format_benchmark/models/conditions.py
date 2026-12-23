"""The experimental conditions: what the model is given as context for a question."""

from enum import StrEnum


class Condition(StrEnum):
    """No facts at all (closed-book baseline), or the question's subgraph serialized in one format.

    Used in the CLI, result files and reports. Every member except `NO_KG` has a format (see
    `models.formats.format_for`). Runs made before phase 3 card T08b have no `natural_language_naive`: their
    `natural_language` results are what is now `natural_language_naive`.
    """

    NO_KG = "no_kg"
    EDGE_LIST = "edge_list"
    NATURAL_LANGUAGE_NAIVE = "natural_language_naive"
    NATURAL_LANGUAGE = "natural_language"
    JSON = "json"
    TURTLE = "turtle"
