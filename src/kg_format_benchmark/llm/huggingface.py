"""LLM backend running Hugging Face `transformers` models locally."""

import gc
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
from jinja2 import TemplateError
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    StoppingCriteriaList,
)
from transformers.utils.hub import cached_file

from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.budget_forcing import (
    DEFAULT_THINKING_BUDGET,
    Completion,
    ThinkingReply,
    think_then_answer,
    thinking_stop_ids,
    to_completion,
)
from kg_format_benchmark.llm.device import (
    Offload,
    effective_dtype,
    empty_cache,
    offload_device_map,
    pick_device,
    place_modules,
)
from kg_format_benchmark.llm.loops import DEFAULT_LOOP_GUARD, LoopCriteria, LoopGuard
from kg_format_benchmark.llm.reasoning_split import (
    opens_thinking,
    split_reasoning,
    strip_special_tokens,
)
from kg_format_benchmark.prompts import Prompt

DEFAULT_MAX_NEW_TOKENS = 48
# Prompts are read in pieces of this many tokens, so that peak memory does not grow with the prompt: Qwen3.5-4B
# cannot read a 12k-token prompt at once on a 12 GB GPU. Shorter prompts are one piece, as without this setting. A
# multiple of 64, the piece size of Qwen's linear attention, so its pieces stay the same.
PREFILL_CHUNK_TOKENS = 2048
# Some chat templates (Llama 3.x) write "Today Date: <date of the run>" into the system message, which
# changes the prompt, and so greedy replies, from day to day. Templates that read `date_string` use this
# fixed date instead (the Llama 3.x template's own fallback); other templates ignore it.
CHAT_TEMPLATE_DATE = "26 Jul 2024"

type ChatMessages = list[dict[str, str]]


def chat_messages(prompt: Prompt, system_role: bool) -> ChatMessages:
    """The prompt as chat messages: a system and a user message, or only a user message.

    Without a system role the system text is put in front of the user text, separated by a
    blank line, for chat templates that reject system messages.
    """
    if system_role:
        return [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}]
    return [{"role": "user", "content": f"{prompt.system}\n\n{prompt.user}"}]


def pad_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """The tokenizer's padding token id, or its end-of-sequence id if it has no padding token."""
    token_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    return cast(int, token_id)  # `transformers` types special-token ids loosely (int, str or lists)


def tokenize_text(tokenizer: PreTrainedTokenizerBase, text: str) -> torch.Tensor:
    """Token ids [1, n] of already-templated text (the template wrote every special token itself)."""
    return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]


def end_of_turn_ids(tokenizer: PreTrainedTokenizerBase, configured: int | list[int] | None) -> set[int]:
    """Token ids that end a reply: the tokenizer's and the generation config's (`configured`) end-of-sequence ids."""
    configured_ids = configured if isinstance(configured, list) else [configured]
    return {token_id for token_id in [cast(int | None, tokenizer.eos_token_id), *configured_ids] if token_id is not None}


def hub_revision(name: str) -> str | None:
    """The Hub commit of the downloaded model, read from its cache path (`.../snapshots/<commit>/config.json`).

    None for local model folders or when the model is not in the Hugging Face cache.
    """
    try:
        config_path = cached_file(name, "config.json")
    except OSError:
        return None
    parts = Path(config_path).parts if config_path else ()
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


class HuggingFaceLLM(LLM):
    """A causal LM from the Hugging Face Hub, loaded on one device, answering one prompt at a time.

    With `thinking`, the chat template's reasoning mode is switched on (`enable_thinking=True`), the thinking
    is capped at `thinking_budget` tokens, cut after the first copy of a loop if `loop_guard` finds one, and
    then closed so that the model answers (see `llm.budget_forcing`); without it, it is switched off
    explicitly, since some models think by default. `max_new_tokens` is the answer budget in both modes.
    `offload` keeps part of the model on the CPU (see `llm.device`).
    """

    def __init__(
        self,
        name: str,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        thinking: bool = False,
        dtype: str = "auto",
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        offload: Offload | None = None,
        loop_guard: LoopGuard | None = DEFAULT_LOOP_GUARD,
    ):
        """Download (first time only) and load the model `name`; `device` defaults to `pick_device()`."""
        self.name = name
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.thinking_budget = thinking_budget
        self.loop_guard = loop_guard
        self.dtype = effective_dtype(dtype, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        # Any: the `transformers` annotations of `.to()` and `.generate()` do not type-check on loaded models
        self._model: Any = AutoModelForCausalLM.from_pretrained(name, dtype=self.dtype)  # on the CPU
        module_names = [module_name for module_name, _module in self._model.named_modules()]
        self._model = place_modules(self._model, offload_device_map(module_names, self.device, offload)).eval()
        self.revision = hub_revision(name)

    def generate(self, prompt: Prompt) -> Generation:
        """Greedy-decode the reply and return only the answer, thinking split off (and budget-forced if on)."""
        started = time.perf_counter()
        rendered = self.render(prompt)
        if self.thinking:
            reply = think_then_answer(rendered, self._complete, self.thinking_budget, self.max_new_tokens)
            return self._thinking_generation(rendered, reply, time.perf_counter() - started)
        completion = self._complete(rendered, self.max_new_tokens, False)
        return self._plain_generation(rendered, completion, time.perf_counter() - started)

    def render(self, prompt: Prompt) -> str:
        """The prompt as text through the model's chat template, without a system role if the template rejects one."""
        try:
            return self._apply_chat_template(chat_messages(prompt, system_role=True))
        except TemplateError:
            return self._apply_chat_template(chat_messages(prompt, system_role=False))

    def close(self) -> None:
        """Delete the model and release the device memory it used."""
        if self._model is None:
            return
        self._model = None
        gc.collect()
        empty_cache(self.device)

    def _thinking_generation(self, rendered: str, reply: ThinkingReply, seconds: float) -> Generation:
        """The generation of a budget-forced thinking reply (see `llm.budget_forcing`)."""
        return Generation(
            text=self._clean(reply.answer),
            prompt_tokens=self._token_count(rendered),
            completion_tokens=reply.completion_tokens,
            seconds=seconds,
            reasoning=reply.reasoning,
            reasoning_tokens=reply.reasoning_tokens,
            thinking_forced=reply.thinking_forced,
            truncated=reply.answer_truncated,
            thinking_stop=reply.thinking_stop,
            loop_period=reply.loop.period if reply.loop else None,
            loop_start_token=reply.loop.start if reply.loop else None,
            reasoning_tokens_generated=reply.reasoning_tokens_generated,
        )

    def _plain_generation(self, rendered: str, completion: Completion, seconds: float) -> Generation:
        """The generation of a reply without thinking; thinking the model does anyway is split off from the answer."""
        split = split_reasoning(completion.text, opened_in_prompt=opens_thinking(rendered))
        return Generation(
            text=self._clean(split.answer),
            prompt_tokens=self._token_count(rendered),
            completion_tokens=completion.tokens,
            seconds=seconds,
            reasoning=split.reasoning,
            reasoning_tokens=self._token_count(split.reasoning) if split.reasoning else None,
        )

    def _complete(self, rendered: str, budget: int, thinking_phase: bool) -> Completion:
        """Greedy `generate` on rendered text; in the thinking phase also stop at the thinking end and at a loop."""
        end_ids = self._stop_ids()
        thinking_ids = thinking_stop_ids(self._tokenizer) if thinking_phase else set()
        input_ids = tokenize_text(self._tokenizer, rendered).to(self.device)
        guard = self.loop_guard if thinking_phase else None
        loop_criteria = LoopCriteria(guard, input_ids.shape[1]) if guard else None
        output = self._greedy(input_ids, torch.ones_like(input_ids), budget, end_ids | thinking_ids, loop_criteria)
        new_ids: Sequence[int] = output[0].tolist()
        loop = loop_criteria.guard.find(new_ids) if loop_criteria and loop_criteria.looping else None
        return to_completion(self._tokenizer, new_ids, end_ids, thinking_ids, budget, loop)

    def _greedy(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        budget: int,
        stop_ids: set[int],
        loop_criteria: LoopCriteria | None,
    ) -> torch.Tensor:
        """Greedy `generate` of at most `budget` tokens per row, stopping at `stop_ids` (and loops); only the new ids."""
        with torch.no_grad():
            output = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=budget,
                do_sample=False,
                temperature=None,  # greedy: unset the model's sampling defaults instead of ignoring them
                top_p=None,
                top_k=None,
                eos_token_id=sorted(stop_ids),
                pad_token_id=pad_token_id(self._tokenizer),
                stopping_criteria=StoppingCriteriaList([loop_criteria]) if loop_criteria else None,
                prefill_chunk_size=PREFILL_CHUNK_TOKENS,
            )
        return output[:, input_ids.shape[1] :]

    def _stop_ids(self) -> set[int]:
        """Token ids that end a reply (see `end_of_turn_ids`)."""
        return end_of_turn_ids(self._tokenizer, self._model.generation_config.eos_token_id)

    def _token_count(self, text: str) -> int:
        """How many tokens `text` has in this model's tokenizer."""
        return tokenize_text(self._tokenizer, text).shape[1]

    def _clean(self, answer: str) -> str:
        """The answer without the special-token strings decoding kept, trimmed."""
        return strip_special_tokens(answer, self._tokenizer.all_special_tokens)

    def _apply_chat_template(self, messages: ChatMessages) -> str:
        """The messages as text, ending with the assistant turn's opening; reasoning mode on or off."""
        return self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            date_string=CHAT_TEMPLATE_DATE,
            enable_thinking=self.thinking,
        )
