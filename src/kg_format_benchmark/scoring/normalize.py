"""Normalize answer strings so that surface differences do not count as wrong answers."""

import re
from urllib.parse import unquote

from kg_format_benchmark.models.formats.turtle import PREFIX_NAME

TURTLE_PREFIX = re.compile(rf"^\s*{PREFIX_NAME}:", re.IGNORECASE)
PERCENT_ESCAPES = re.compile(r"(?<!\\)(?:%[0-9A-Fa-f]{2})+")  # `\%` is a literal percent sign in a Turtle local name


def normalize(text: str) -> str:
    """Normalize an answer for comparison.

    Drops a leading Turtle prefix (`ex:Comedy` -> `Comedy`), decodes the percent escapes of Turtle
    local names (`Say_%22hi%22` -> `Say_"hi"`), lowercases, turns punctuation and '_'
    into spaces and removes the articles a/an/the. '_' counts as punctuation so Turtle IRIs
    (`Hooker_s`) match labels (`Hooker's`).
    """
    text = TURTLE_PREFIX.sub("", text)
    text = PERCENT_ESCAPES.sub(lambda match: unquote(match.group()), text)
    text = re.sub(r"[\W_]+", " ", text.lower())
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())
