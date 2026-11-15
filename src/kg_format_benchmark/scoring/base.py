"""The scores of one model reply."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Score:
    """Scores of one reply: Hits@1 (first answer correct) and F1 over the answer set, both in [0, 1]."""

    hits_at_1: float
    f1: float
