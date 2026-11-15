"""Score replies to multiple-choice questions: find the chosen option, compare it with the answer."""

import re
from collections.abc import Mapping

from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.normalize import normalize


def extract_choice(reply: str, options: Mapping[str, str]) -> str | None:
    """Find the option letter a reply chooses, or None if it chooses none.

    Tried in order:
    1. a letter followed by ')' anywhere: 'B)', 'The correct answer is B) ...'
    2. a leading letter, unless a lowercase word follows it ('B', '**B**', 'B.', but not 'A protein ...')
    3. 'answer is B' (case-insensitive)
    4. the reply is exactly one option's text, without the letter
    """
    letter_class = "".join(options)
    match = (
        re.search(rf"\b([{letter_class}])\)", reply)
        or re.match(rf"\W*([{letter_class}])\b(?!\s+[a-z])", reply)
        or re.search(rf"answer is\W*([{letter_class}])\b", reply, re.IGNORECASE)
    )
    if match:
        return match.group(1).upper()
    return _option_by_text(reply, options)


def score_choice(reply: str, options: Mapping[str, str], answer: str) -> Score:
    """1.0 for both metrics if the chosen option is the correct one, else 0.0."""
    hit = float(extract_choice(reply, options) == answer)
    return Score(hit, hit)


def _option_by_text(reply: str, options: Mapping[str, str]) -> str | None:
    """The letter of the only option whose normalized text equals the normalized reply, if there is one."""
    normalized_reply = normalize(reply)
    matching = [letter for letter, text in options.items() if normalized_reply and normalize(text) == normalized_reply]
    return matching[0] if len(matching) == 1 else None
