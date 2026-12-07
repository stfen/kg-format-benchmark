"""Score raw model replies against a question's gold answer (Hits@1 and F1)."""

from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.open_answers import AnswerAliases
from kg_format_benchmark.scoring.scorer import parse, score

__all__ = ["AnswerAliases", "Score", "parse", "score"]
