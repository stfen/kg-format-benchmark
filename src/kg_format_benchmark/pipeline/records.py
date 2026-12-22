"""The rows written to a run folder: one per prompt, one per generation."""

from dataclasses import asdict, dataclass, field
from typing import Any

type PredictionKey = tuple[str, str, str, str, str]  # (benchmark, question id, variant, model, condition)


@dataclass(frozen=True)
class PromptRecord:
    """The exact prompt of one question under one subgraph variant and condition (the same for every model)."""

    benchmark: str
    question_id: str
    variant: str
    condition: str
    system: str
    user: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return asdict(self)


@dataclass(frozen=True)
class PredictionRecord:
    """Everything about one generation: what was asked, which model answered, the reply and its scores.

    `model` is the model's key (Hub id, '+thinking' with reasoning on), `model_name` its Hub id.
    `parsed` is what the scorer read from the reply (chosen letter or entity names); empty means the
    model did not follow the answer format. `hits_at_1` / `f1` accept only the gold names;
    `hits_at_1_alias` / `f1_alias` also accept the aliases in `gold_aliases`. `reasoning` is the
    thinking of a reasoning model, kept apart from `reply` (after a loop, only up to the loop's first
    copy). On a generation error the scores are None and `error` is set.

    `variant` is the subgraph variant's id (`models.variants.Variant.id`), built from `subgraph_seed`,
    `noise` and `ablation`. The subgraph fields describe the variant's triples whatever the condition
    (also for `no_kg`, which does not show them): `subgraph_triples` = `evidence_triples` +
    `distractor_triples`, `subgraph_sha256` is the checksum of the triples in their order, and
    `answer_in_context` says whether a gold answer or one of its aliases is a head or tail of them.

    `station` (host) and `session` say which session wrote the row (`pipeline.run_dir` session files). A unit whose
    prompt this model already answered reuses that reply instead of generating it again; `reused_from` is then the
    work-unit key of the generation it copies.

    Readers work on the raw JSON rows, so older prediction files with fields this class no longer has
    (`soft_tokens` of the KG embedding condition, removed in phase 3) still summarize and show, and so do
    files without fields added later (the loop and session fields of phase 3); rows without `variant` (before phase 3)
    are read as `models.variants.LEGACY_VARIANT_ID`.
    """

    run: str
    benchmark: str
    question_id: str
    variant: str
    kind: str
    condition: str
    model: str
    model_name: str
    thinking: bool
    model_revision: str | None
    device: str
    gold: tuple[str, ...]
    subgraph_triples: int
    triple_order: str
    subgraph_seed: int
    noise: str
    ablation: str
    evidence_triples: int
    distractor_triples: int
    subgraph_sha256: str
    answer_in_context: bool
    gold_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    reply: str | None = None
    parsed: tuple[str, ...] = ()
    hits_at_1: float | None = None
    f1: float | None = None
    hits_at_1_alias: float | None = None
    f1_alias: float | None = None
    reasoning: str | None = None
    reasoning_tokens: int | None = None  # thinking tokens kept (a loop cut after its first copy)
    thinking_forced: bool | None = None  # thinking hit its budget or a loop and was closed for the model
    thinking_stop: str | None = None  # "closed", "budget" or "loop"; None without a thinking block
    loop_period: int | None = None  # tokens per copy of the loop the thinking was cut at
    loop_start_token: int | None = None  # where that loop began, in the generated thinking tokens
    reasoning_tokens_generated: int | None = None  # thinking tokens generated, a cut-off loop included
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    hit_max_new_tokens: bool | None = None
    seconds: float | None = None
    error: str | None = None
    station: str | None = None
    session: str | None = None
    reused_from: PredictionKey | None = None

    @property
    def key(self) -> PredictionKey:
        """Identifies the generation within a run; used to skip finished work on resume."""
        return (self.benchmark, self.question_id, self.variant, self.model, self.condition)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return asdict(self)
