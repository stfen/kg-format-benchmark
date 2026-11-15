"""Score replies to open questions: a separator-delimited list of entity names, most likely first."""

from collections.abc import Iterable

from kg_format_benchmark.prompts.templates import ANSWER_SEPARATOR
from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.normalize import normalize


def parse_entities(reply: str) -> list[str]:
    """Split a reply on the answer separator into normalized, non-empty answers.

    Reply order and duplicates are kept, because Hits@1 looks only at the first answer.
    """
    return [answer for part in reply.split(ANSWER_SEPARATOR) if (answer := normalize(part))]


def score_entities(reply: str, gold: Iterable[str]) -> Score:
    """Hits@1 on the reply's first answer, F1 between the sets of predicted and gold answers."""
    predictions = parse_entities(reply)
    gold_set = {normalize(answer) for answer in gold}
    hits_at_1 = float(bool(predictions) and predictions[0] in gold_set)
    prediction_set = set(predictions)
    true_positives = len(prediction_set & gold_set)
    precision = true_positives / len(prediction_set) if prediction_set else 0.0
    recall = true_positives / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(hits_at_1, f1)
