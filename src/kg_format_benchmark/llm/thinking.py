"""Budget forcing for reasoning models: cap the thinking at N tokens, then make the model answer.

Greedy decoding makes small reasoning models loop until any token limit is used up, which leaves no
answer. So a thinking model's reply is generated in two phases, the same way for every condition:

1. Thinking: up to `thinking_budget` tokens, stopping early when the model closes its thinking block.
2. Answer: the thinking block is closed (by the model, or forced by appending the closing delimiter),
   and the answer is generated with the normal answer budget, as for a model without thinking.

A model that answers without opening a thinking block keeps its phase-1 text as the answer.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from transformers import PreTrainedTokenizerBase

from kg_format_benchmark.llm.reasoning import THINKING_DELIMITERS, ThinkingDelimiters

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


@dataclass(frozen=True)
class Completion:
    """The continuation of one prompt: text with special tokens kept, but without a final end-of-turn token."""

    text: str
    tokens: int  # generated tokens, the stopping token included
    stop_reason: StopReason


type Complete = Callable[[str, int, bool], Completion]  # (prompt text, token budget, stop at thinking end)


@dataclass(frozen=True)
class ThinkingReply:
    """A reasoning model's reply after budget forcing; `answer` still contains special-token strings."""

    reasoning: str | None
    answer: str
    completion_tokens: int  # thinking + answer tokens (a forced closing delimiter is not counted)
    reasoning_tokens: int | None
    thinking_forced: bool  # the thinking hit the budget and was closed for the model
    answer_truncated: bool  # the answer hit its own budget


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
) -> Completion:
    """A completion from generated ids: a final end-of-turn token is dropped, a final closing delimiter kept."""
    ids = list(token_ids)
    if ids and ids[-1] in thinking_ids:
        reason = StopReason.THINKING_END
    elif ids and ids[-1] in end_ids:
        reason, ids = StopReason.END_OF_TURN, ids[:-1]
    else:
        reason = StopReason.LENGTH if len(ids) >= budget else StopReason.END_OF_TURN
    text = cast(str, tokenizer.decode(ids, skip_special_tokens=False))  # one sequence of ids decodes to one string
    return Completion(text, len(token_ids), reason)


def think_then_answer(rendered: str, complete: Complete, thinking_budget: int, answer_budget: int) -> ThinkingReply:
    """Run both phases for a prompt rendered with the thinking model's chat template."""
    first = complete(rendered, thinking_budget, True)
    delimiters = _delimiters(rendered, first.text)
    if delimiters is None:
        if first.tokens > answer_budget:
            # Greedy decoding: regenerating with the answer budget gives the same answer cut at that budget.
            first = complete(rendered, answer_budget, False)
        return ThinkingReply(None, first.text, first.tokens, None, False, first.stop_reason is StopReason.LENGTH)
    closed = delimiters.closing in first.text
    thinking = first.text.split(delimiters.closing, 1)[0] if closed else first.text + FORCED_END_NOTE
    answer = complete(rendered + thinking + delimiters.closing + ANSWER_GAP, answer_budget, False)
    return ThinkingReply(
        reasoning=thinking.removesuffix(FORCED_END_NOTE).split(delimiters.opening, 1)[-1].strip(),
        answer=answer.text,
        completion_tokens=first.tokens + answer.tokens,
        reasoning_tokens=first.tokens,
        thinking_forced=not closed,
        answer_truncated=answer.stop_reason is StopReason.LENGTH,
    )


def _delimiters(prompt: str, generated: str) -> ThinkingDelimiters | None:
    """The delimiters of the thinking block the prompt or the generated text opened; None if there is none."""
    stripped = prompt.rstrip()
    for delimiters in THINKING_DELIMITERS:
        if stripped.endswith(delimiters.opening) or delimiters.opening in generated:
            return delimiters
    return None
