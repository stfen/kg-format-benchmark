"""The rows written to a run folder: one per prompt, one per generation."""

from dataclasses import asdict, dataclass, field
from typing import Any

type PredictionKey = tuple[str, str, str, str]  # (benchmark, question id, model, condition)


@dataclass(frozen=True)
class PromptRecord:
    """The exact prompt of one question under one condition (the same for every model)."""

    benchmark: str
    question_id: str
    condition: str
    system: str
    user: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return asdict(self)


@dataclass(frozen=True)
class PredictionRecord:
    """Everything about one generation: what was asked, which model answered, the reply and its scores.

    `parsed` is what the scorer read from the reply (chosen letter or entity names); empty means the
    model did not follow the answer format. On a generation error the scores are None and `error` is set.
    """

    run: str
    benchmark: str
    question_id: str
    kind: str
    condition: str
    model: str
    model_revision: str | None
    device: str
    gold: tuple[str, ...]
    subgraph_triples: int
    meta: dict[str, Any] = field(default_factory=dict)
    reply: str | None = None
    parsed: tuple[str, ...] = ()
    hits_at_1: float | None = None
    f1: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    hit_max_new_tokens: bool | None = None
    seconds: float | None = None
    error: str | None = None

    @property
    def key(self) -> PredictionKey:
        """Identifies the generation within a run; used to skip finished work on resume."""
        return (self.benchmark, self.question_id, self.model, self.condition)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return asdict(self)
