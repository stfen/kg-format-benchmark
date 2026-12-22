"""Batched greedy decoding with Hugging Face `transformers`: several prompts per `generate` call, padded on the left.

Prompts are grouped by length so that a batch pads little. Every row of a batch is budget-forced and loop-guarded
on its own (`llm.budget_forcing`, `llm.loops`), so a row's reply has the same fields as from `HuggingFaceLLM`.
Whether it also has the same tokens is measured, not assumed: padding changes the shapes of the computation.
"""

import time
from collections.abc import Collection, Sequence
from typing import Any

import torch

from kg_format_benchmark.llm.base import Generation
from kg_format_benchmark.llm.budget_forcing import Completion, think_then_answer_batch, thinking_stop_ids, to_completion
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM, pad_token_id, tokenize_text
from kg_format_benchmark.llm.loops import LoopCriteria
from kg_format_benchmark.prompts import Prompt


def length_groups(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Indices of the prompts in batches of at most `batch_size`, shortest prompts first; equal lengths keep their order."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def left_pad(rows: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids [rows, longest] padded on the left with `pad_id`, and the attention mask that hides the padding."""
    longest = max(len(row) for row in rows)
    ids = [[pad_id] * (longest - len(row)) + list(row) for row in rows]
    mask = [[0] * (longest - len(row)) + [1] * len(row) for row in rows]
    return torch.tensor(ids), torch.tensor(mask)


def row_ids(generated: Sequence[int], stop_ids: Collection[int], stopped_at: int | None) -> tuple[list[int], bool]:
    """One row's own ids out of a batch's generated ids, and whether the loop guard stopped it.

    A row ends with its first stop id, or where the guard stopped it (`stopped_at` ids, see `LoopCriteria`) if
    that came first; the padding a finished row gets while the batch goes on is dropped. A row that ended on its
    own at the very step the guard flagged it counts as ended, as in an unbatched `generate`.
    """
    natural = next((index + 1 for index, token_id in enumerate(generated) if token_id in stop_ids), None)
    if stopped_at is not None and (natural is None or stopped_at < natural):
        return list(generated[:stopped_at]), True
    return list(generated[:natural]), False


class BatchedHuggingFaceLLM(HuggingFaceLLM):
    """`HuggingFaceLLM` that answers a list of prompts in batches of `batch_size`, grouped by prompt length.

    A reply's `seconds` is its batch's time divided by the batch's rows. `generate` (one prompt) is unchanged.
    """

    def __init__(self, name: str, batch_size: int = 1, **settings: Any):
        """Load the model as `HuggingFaceLLM` does; `settings` are its keyword arguments."""
        super().__init__(name, **settings)
        self.batch_size = batch_size

    def generate_batch(self, prompts: Sequence[Prompt]) -> list[Generation]:
        """Answer the prompts in batches of similar length; the replies come back in the prompts' order."""
        rendered = [self.render(prompt) for prompt in prompts]
        generations: dict[int, Generation] = {}
        for group in length_groups([self._token_count(text) for text in rendered], self.batch_size):
            replies = self._generate_group([rendered[index] for index in group])
            generations |= dict(zip(group, replies, strict=True))
        return [generations[index] for index in range(len(prompts))]

    def _generate_group(self, rendered: list[str]) -> list[Generation]:
        """Answer one batch of rendered prompts, with budget forcing per row if thinking is on."""
        started = time.perf_counter()
        if self.thinking:
            replies = think_then_answer_batch(rendered, self._complete_batch, self.thinking_budget, self.max_new_tokens)
            seconds = (time.perf_counter() - started) / len(rendered)
            return [self._thinking_generation(text, reply, seconds) for text, reply in zip(rendered, replies, strict=True)]
        completions = self._complete_batch(rendered, self.max_new_tokens, False)
        seconds = (time.perf_counter() - started) / len(rendered)
        return [self._plain_generation(text, completion, seconds) for text, completion in zip(rendered, completions, strict=True)]

    def _complete_batch(self, texts: Sequence[str], budget: int, thinking_phase: bool) -> list[Completion]:
        """`_complete` for several texts in one left-padded `generate`; the loop guard stops and cuts each row on its own."""
        end_ids = self._stop_ids()
        thinking_ids = thinking_stop_ids(self._tokenizer) if thinking_phase else set()
        rows = [tokenize_text(self._tokenizer, text)[0].tolist() for text in texts]
        input_ids, attention_mask = left_pad(rows, pad_token_id(self._tokenizer))
        guard = self.loop_guard if thinking_phase else None
        loop_criteria = LoopCriteria(guard, input_ids.shape[1]) if guard else None
        output = self._greedy(
            input_ids.to(self.device), attention_mask.to(self.device), budget, end_ids | thinking_ids, loop_criteria
        )
        completions: list[Completion] = []
        for row, generated in enumerate(output.tolist()):
            stopped_at = loop_criteria.stopped_at.get(row) if loop_criteria else None
            ids, looped = row_ids(generated, end_ids | thinking_ids, stopped_at)
            loop = guard.find(ids) if looped and guard else None
            completions.append(to_completion(self._tokenizer, ids, end_ids, thinking_ids, budget, loop))
        return completions
