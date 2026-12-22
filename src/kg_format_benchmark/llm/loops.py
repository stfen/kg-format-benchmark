"""Loop detection for greedy thinking: find a tail that repeats one block of tokens, and stop generating there.

Under greedy decoding a small reasoning model that has repeated a block a few times almost never leaves the
loop again, so the rest of its thinking budget is wasted. The guard never changes a token of a trace that does
not loop: it only stops generation early.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
from transformers import StoppingCriteria

MIN_REPEATS = 3
MAX_PERIOD = 256
MIN_SPAN = 24
CHECK_EVERY = 8  # tokens between two checks of a running generation


@dataclass(frozen=True)
class Loop:
    """A tail of `repeats` back-to-back copies of the block `token_ids[start : start + period]`."""

    start: int
    period: int
    repeats: int


def find_loop(
    token_ids: Sequence[int], *, min_repeats: int = MIN_REPEATS, max_period: int = MAX_PERIOD, min_span: int = MIN_SPAN
) -> Loop | None:
    """The loop the ids end in, with the shortest period up to `max_period`; None if they do not end in one.

    A loop is a tail made of at least `min_repeats` back-to-back copies of one block of `period` tokens that
    cover at least `min_span` tokens (`period * repeats`). A partial copy may follow the last whole one, since
    generation stops anywhere. `start` is where the repetition begins, so `token_ids[: start + period]` is the
    text before the loop plus its first copy.
    """
    length = len(token_ids)
    for period in range(1, min(max_period, length // min_repeats) + 1):
        position = length - period - 1
        while position >= 0 and token_ids[position] == token_ids[position + period]:
            position -= 1
        repeating = length - position - 1  # the tail that repeats with this period
        repeats = repeating // period
        if repeats >= min_repeats and period * repeats >= min_span:
            return Loop(start=length - repeating, period=period, repeats=repeats)
    return None


@dataclass(frozen=True)
class LoopGuard:
    """What counts as a loop (see `find_loop`); the thinking of a model is cut when it ends in one."""

    min_repeats: int = MIN_REPEATS
    max_period: int = MAX_PERIOD
    min_span: int = MIN_SPAN

    @property
    def window(self) -> int:
        """How many of the latest ids one check looks at: enough for any qualifying loop plus a partial copy.

        A period needs `max(min_repeats, ceil(min_span / period))` whole copies, so a long `min_span` with short
        periods can need more than `min_repeats` copies of the longest period.
        """
        return max(
            period * max(self.min_repeats, math.ceil(self.min_span / period)) + period - 1
            for period in range(1, self.max_period + 1)
        )

    def find(self, token_ids: Sequence[int]) -> Loop | None:
        """`find_loop` with this guard's settings."""
        return find_loop(token_ids, min_repeats=self.min_repeats, max_period=self.max_period, min_span=self.min_span)


DEFAULT_LOOP_GUARD = LoopGuard()


@dataclass(frozen=True)
class Detection:
    """Where the guard stopped a generation: after `at_token` generated tokens, which end in `loop`."""

    loop: Loop
    at_token: int


def first_detection(token_ids: Sequence[int], guard: LoopGuard, after: int = 0) -> Detection | None:
    """Where the guard would stop the generation of `token_ids`, checking as `LoopCriteria` does; None if never.

    Pure replay of a stored trace, for tuning the guard on old runs, or of a chunk generated without the guard.
    `after` skips the checks of the first `after` ids, which an earlier call already replayed.
    """
    first_check = (after // CHECK_EVERY + 1) * CHECK_EVERY
    for end in range(first_check, len(token_ids) + 1, CHECK_EVERY):
        if guard.find(token_ids[max(0, end - guard.window) : end]) is not None:
            loop = guard.find(token_ids[:end])
            if loop is not None:
                return Detection(loop, end)
    return None


class LoopCriteria(StoppingCriteria):
    """Stops each row of a greedy `generate` once its generated ids end in a loop; works on batches.

    Every `CHECK_EVERY` generated tokens it runs the guard on the last `guard.window` generated ids of each row.
    `looping` holds the rows it stopped and `stopped_at` how many ids each had generated then. A batch row that
    already ended and is being padded can also be flagged, so callers check for a natural end first.
    """

    def __init__(self, guard: LoopGuard, prompt_length: int):
        """Guard the ids generated after the first `prompt_length` ids (the prompt, padding included)."""
        self.guard = guard
        self.prompt_length = prompt_length
        self.looping: set[int] = set()
        self.stopped_at: dict[int, int] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor] | None, **kwargs: object) -> torch.BoolTensor:
        """One flag per row: True for the rows whose generated ids end in a loop (checked every `CHECK_EVERY` steps)."""
        length = input_ids.shape[1]
        if (length - self.prompt_length) % CHECK_EVERY == 0:
            windows = input_ids[:, max(self.prompt_length, length - self.guard.window) :].tolist()
            found = {row for row, window in enumerate(windows) if row not in self.looping and self.guard.find(window) is not None}
            self.stopped_at |= dict.fromkeys(found, length - self.prompt_length)
            self.looping |= found
        stop = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        stop[sorted(self.looping)] = True
        return cast(torch.BoolTensor, stop)
