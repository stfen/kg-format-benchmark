"""Budget forcing for reasoning models: cap the thinking, cut it at a loop, then make the model answer.

Greedy decoding makes small reasoning models loop until any token limit is used up, which leaves no
answer. So a thinking model's reply is generated in two phases, the same way for every condition:

1. Thinking: up to `thinking_budget` tokens, stopping early when the model closes its thinking block,
   or when the backend's loop guard finds the thinking repeating itself (see `llm.loops`). A loop is cut
   after its first copy.
2. Answer: the thinking block is closed (by the model, or forced by appending `FORCED_END_NOTE` and the
   closing delimiter, the same at the budget and at a loop), and the answer is generated with the normal
   answer budget and no loop guard, as for a model without thinking.

A model that answers without opening a thinking block keeps its phase-1 text as the answer.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from transformers import PreTrainedTokenizerBase

from kg_format_benchmark.llm.loops import Loop
from kg_format_benchmark.llm.reasoning_split import THINKING_DELIMITERS, ThinkingDelimiters

DEFAULT_THINKING_BUDGET = 4096
ANSWER_GAP = "\n\n"  # what chat templates put between a closed thinking block and the answer
# Appended to cut-off thinking before it is closed (wording from Qwen's guide to thinking budgets), so the
# model answers instead of continuing to reason in the answer.
FORCED_END_NOTE = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
)


class StopReason(StrEnum):
    """Why a completion ended."""

    END_OF_TURN = "end_of_turn"  # an end-of-sequence / end-of-turn token
    THINKING_END = "thinking_end"  # the closing delimiter of a thinking block
    LENGTH = "length"  # the token budget was used up
    LOOP = "loop"  # the loop guard found the text repeating itself


class ThinkingStop(StrEnum):
    """How the thinking ended: closed by the model, or closed for it at the budget or at a loop."""

    CLOSED = "closed"
    BUDGET = "budget"
    LOOP = "loop"


@dataclass(frozen=True)
class Completion:
    """The continuation of one prompt: text with special tokens kept, but without a final end-of-turn token.

    After a loop (`stop_reason` LOOP), `text` ends after the loop's first copy and `loop` says where it was.
    """

    text: str
    tokens: int  # generated tokens, the stopping token included
    stop_reason: StopReason
    loop: Loop | None = None


# (prompt text, token budget, thinking phase: also stop at the end of the thinking and at a loop)
type Complete = Callable[[str, int, bool], Completion]
# the same for several prompt texts at once, one completion per text in their order
type CompleteBatch = Callable[[Sequence[str], int, bool], list[Completion]]


@dataclass(frozen=True)
class ThinkingReply:
    """A reasoning model's reply after budget forcing; `answer` still contains special-token strings.

    `thinking_stop`, `loop` and the reasoning token counts are None when the model opened no thinking block.
    """

    reasoning: str | None
    answer: str
    completion_tokens: int  # generated thinking + answer tokens (a forced closing delimiter is not counted)
    reasoning_tokens: int | None  # thinking tokens kept, before the forced end
    reasoning_tokens_generated: int | None  # thinking tokens generated, a cut-off loop included
    thinking_stop: ThinkingStop | None
    loop: Loop | None  # positions in the generated thinking tokens
    answer_truncated: bool  # the answer hit its own budget

    @property
    def thinking_forced(self) -> bool:
        """Whether the thinking was closed for the model (at the budget or at a loop)."""
        return self.thinking_stop in (ThinkingStop.BUDGET, ThinkingStop.LOOP)


def thinking_stop_ids(tokenizer: PreTrainedTokenizerBase) -> set[int]:
    """Token ids of every known closing delimiter that is a single token in this tokenizer."""
    ids: set[int] = set()
    for delimiters in THINKING_DELIMITERS:
        encoded = tokenizer.encode(delimiters.closing, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(encoded[0])
    return ids


def to_completion(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: Sequence[int],
    end_ids: Collection[int],
    thinking_ids: Collection[int],
    budget: int,
    loop: Loop | None = None,
) -> Completion:
    """A completion from generated ids: a final end-of-turn token is dropped, a final closing delimiter kept.

    A `loop` the guard stopped at cuts the ids after its first copy, unless the ids ended on their own.
    """
    ids = list(token_ids)
    if ids and ids[-1] in thinking_ids:
        reason = StopReason.THINKING_END
    elif ids and ids[-1] in end_ids:
        reason, ids = StopReason.END_OF_TURN, ids[:-1]
    elif loop is not None:
        reason, ids = StopReason.LOOP, ids[: loop.start + loop.period]
    else:
        reason = StopReason.LENGTH if len(ids) >= budget else StopReason.END_OF_TURN
    text = cast(str, tokenizer.decode(ids, skip_special_tokens=False))  # one sequence of ids decodes to one string
    return Completion(text, len(token_ids), reason, loop if reason is StopReason.LOOP else None)


def think_then_answer(rendered: str, complete: Complete, thinking_budget: int, answer_budget: int) -> ThinkingReply:
    """Run both phases for a prompt rendered with the thinking model's chat template."""

    def complete_each(texts: Sequence[str], budget: int, thinking_phase: bool) -> list[Completion]:
        """`complete` for each text in turn."""
        return [complete(text, budget, thinking_phase) for text in texts]

    return think_then_answer_batch([rendered], complete_each, thinking_budget, answer_budget)[0]


def think_then_answer_batch(
    rendered: Sequence[str], complete: CompleteBatch, thinking_budget: int, answer_budget: int
) -> list[ThinkingReply]:
    """Run both phases for several prompts: every prompt's thinking in one call, then every answer that is needed in one call.

    Each prompt gets the same reply as from `think_then_answer` with a `complete` that gives the same completions.
    """
    firsts = complete(rendered, thinking_budget, True)
    follow_ups = [_follow_up(prompt, first, answer_budget) for prompt, first in zip(rendered, firsts, strict=True)]
    pending = [index for index, follow_up in enumerate(follow_ups) if follow_up is not None]
    seconds = complete([cast(str, follow_ups[index]) for index in pending], answer_budget, False) if pending else []
    answers = dict(zip(pending, seconds, strict=True))
    return [_reply(prompt, first, answers.get(index)) for index, (prompt, first) in enumerate(zip(rendered, firsts, strict=True))]


def _follow_up(rendered: str, first: Completion, answer_budget: int) -> str | None:
    """The prompt of the answer phase after the thinking phase gave `first`; None if `first` is already the answer.

    A model that opened no thinking block is asked again with the answer budget if its text is longer or looped:
    under greedy decoding that gives the same answer cut at that budget, and the loop guard never cuts an answer.
    """
    delimiters = _delimiters(rendered, first.text)
    if delimiters is None:
        return rendered if first.tokens > answer_budget or first.stop_reason is StopReason.LOOP else None
    return rendered + _kept_thinking(first, delimiters) + delimiters.closing + ANSWER_GAP


def _reply(rendered: str, first: Completion, answer: Completion | None) -> ThinkingReply:
    """The reply from the thinking phase's completion and the answer phase's (None if there was none)."""
    delimiters = _delimiters(rendered, first.text)
    if delimiters is None:
        final = answer or first
        return ThinkingReply(None, final.text, final.tokens, None, None, None, None, final.stop_reason is StopReason.LENGTH)
    if answer is None:
        raise ValueError("a reply that opened a thinking block needs an answer phase")
    return ThinkingReply(
        reasoning=_kept_thinking(first, delimiters).removesuffix(FORCED_END_NOTE).split(delimiters.opening, 1)[-1].strip(),
        answer=answer.text,
        completion_tokens=first.tokens + answer.tokens,
        reasoning_tokens=first.tokens if first.loop is None else first.loop.start + first.loop.period,
        reasoning_tokens_generated=first.tokens,
        thinking_stop=_thinking_stop(first, delimiters),
        loop=first.loop,
        answer_truncated=answer.stop_reason is StopReason.LENGTH,
    )


def _kept_thinking(first: Completion, delimiters: ThinkingDelimiters) -> str:
    """The thinking the answer phase continues from: up to the model's closing delimiter, else with `FORCED_END_NOTE`."""
    if _thinking_stop(first, delimiters) is ThinkingStop.CLOSED:
        return first.text.split(delimiters.closing, 1)[0]
    return first.text + FORCED_END_NOTE


def _thinking_stop(first: Completion, delimiters: ThinkingDelimiters) -> ThinkingStop:
    """How the thinking phase ended; thinking that ends its turn without closing counts as `budget` (forced)."""
    if delimiters.closing in first.text:
        return ThinkingStop.CLOSED
    return ThinkingStop.LOOP if first.stop_reason is StopReason.LOOP else ThinkingStop.BUDGET


def _delimiters(prompt: str, generated: str) -> ThinkingDelimiters | None:
    """The delimiters of the thinking block the prompt or the generated text opened; None if there is none."""
    stripped = prompt.rstrip()
    for delimiters in THINKING_DELIMITERS:
        if stripped.endswith(delimiters.opening) or delimiters.opening in generated:
            return delimiters
    return None
