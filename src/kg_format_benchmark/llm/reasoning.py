"""Separate a reasoning model's thinking from its final answer."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class ThinkingDelimiters:
    """The strings a model family wraps its thinking in."""

    opening: str
    closing: str


THINKING_DELIMITERS = (
    ThinkingDelimiters("<think>", "</think>"),  # Qwen3 / Qwen3.5
    ThinkingDelimiters("<|channel>thought", "<channel|>"),  # Gemma 4
)


@dataclass(frozen=True)
class SplitReply:
    """A raw reply split into thinking (None if the model did not think) and the answer after it."""

    reasoning: str | None
    answer: str


def split_reasoning(text: str, opened_in_prompt: bool = False) -> SplitReply:
    """Split raw generated text (special tokens kept) into reasoning and answer.

    - Closing delimiter present: everything before the last one is reasoning, the rest is the answer.
    - Opening delimiter but no closing one: the model was cut off while thinking, so the answer is empty.
    - Neither: if the chat template already opened the thinking block (`opened_in_prompt`, as Qwen
      does with thinking on), all text is unfinished reasoning; otherwise all text is the answer.
    """
    for delimiters in THINKING_DELIMITERS:
        if delimiters.closing in text:
            before, _, answer = text.rpartition(delimiters.closing)
            return SplitReply(before.split(delimiters.opening, 1)[-1].strip(), answer)
        if delimiters.opening in text:
            _, _, reasoning = text.partition(delimiters.opening)
            return SplitReply(reasoning.strip(), "")
    if opened_in_prompt:
        return SplitReply(text.strip(), "")
    return SplitReply(None, text)


def opens_thinking(prompt_text: str) -> bool:
    """Whether a rendered prompt ends inside an open thinking block (the model continues the thinking)."""
    stripped = prompt_text.rstrip()
    return any(stripped.endswith(delimiters.opening) for delimiters in THINKING_DELIMITERS)


def strip_special_tokens(text: str, special_tokens: Iterable[str]) -> str:
    """Remove special-token strings (end-of-turn markers etc.) left in a reply decoded with them kept."""
    for token in sorted(set(special_tokens), key=len, reverse=True):
        if token:
            text = text.replace(token, "")
    return text.strip()
