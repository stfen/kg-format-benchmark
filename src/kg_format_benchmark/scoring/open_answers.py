"""Score replies to open questions: a separator-delimited list of entity names, most likely first."""

from collections.abc import Collection, Iterable, Mapping

from kg_format_benchmark.prompts.templates import ANSWER_SEPARATOR
from kg_format_benchmark.scoring.base import Score
from kg_format_benchmark.scoring.normalize import normalize

FALLBACK_SEPARATOR = ","  # used only when a reply has no ANSWER_SEPARATOR and is not itself a known answer

type AnswerAliases = Mapping[str, Collection[str]]  # gold answer -> other names that count as that answer


def parse_entities(reply: str, known_answers: Collection[str] = frozenset()) -> list[str]:
    """Split a reply into normalized, non-empty answers.

    Answers are split on the answer separator. A reply without it is split on commas instead
    ("Syria, Algeria, Egypt"), unless the whole reply is one of `known_answers` (normalized), so a
    correct name with a comma ("Washington, D.C.") stays one answer. Reply order and duplicates are
    kept, because Hits@1 looks only at the first answer.
    """
    separator = ANSWER_SEPARATOR
    if ANSWER_SEPARATOR not in reply and normalize(reply) not in known_answers:
        separator = FALLBACK_SEPARATOR
    return [answer for part in reply.split(separator) if (answer := normalize(part))]


def gold_forms(gold: Iterable[str], aliases: AnswerAliases | None = None) -> dict[str, str]:
    """Every accepted normalized form -> the normalized gold answer it stands for.

    Without aliases each gold answer stands only for itself. A form shared by two gold answers keeps
    the first one, so it is never counted twice.
    """
    forms: dict[str, str] = {}
    for answer in gold:
        canonical = normalize(answer)
        forms.setdefault(canonical, canonical)
        for alias in (aliases or {}).get(answer, ()):
            if form := normalize(alias):
                forms.setdefault(form, canonical)
    return forms


def score_entities(reply: str, gold: Iterable[str], aliases: AnswerAliases | None = None) -> Score:
    """Hits@1 on the reply's first answer, F1 between the sets of predicted and gold answers.

    With `aliases`, a predicted name that is an alias of a gold answer counts as that gold answer;
    several names of the same gold answer count once.
    """
    gold = list(gold)
    forms = gold_forms(gold, aliases)
    predictions = [forms.get(answer, answer) for answer in parse_entities(reply, forms)]
    gold_set = set(forms.values())
    hits_at_1 = float(bool(predictions) and predictions[0] in gold_set)
    prediction_set = set(predictions)
    true_positives = len(prediction_set & gold_set)
    precision = true_positives / len(prediction_set) if prediction_set else 0.0
    recall = true_positives / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Score(hits_at_1, f1)
