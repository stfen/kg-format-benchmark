"""LLM backend running Hugging Face `transformers` models locally."""

import gc
import time
from pathlib import Path

import torch
from jinja2 import TemplateError
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from transformers.utils import cached_file

from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.device import (
    dtype_for,
    empty_cache,
    pick_device,
    resolve_dtype,
)
from kg_format_benchmark.llm.reasoning import (
    opens_thinking,
    split_reasoning,
    strip_special_tokens,
)
from kg_format_benchmark.llm.soft_prompt import (
    SoftPromptInputs,
    build_soft_inputs,
    greedy_decode,
    tokenize_text,
)
from kg_format_benchmark.prompts import Prompt

DEFAULT_MAX_NEW_TOKENS = 48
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
    return tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id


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

    With `thinking`, the chat template's reasoning mode is switched on (`enable_thinking=True`) and the
    thinking is split off the reply; without it, it is switched off explicitly, since some models think
    by default. A `soft_prompt_encoder` (see `kge`) is needed only for prompts of the KG embedding condition.
    """

    def __init__(
        self,
        name: str,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        thinking: bool = False,
        dtype: str = "auto",
        soft_prompt_encoder: torch.nn.Module | None = None,
    ):
        """Download (first time only) and load the model `name`; `device` defaults to `pick_device()`."""
        self.name = name
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.dtype = resolve_dtype(dtype) or dtype_for(self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        self._model = AutoModelForCausalLM.from_pretrained(name, dtype=self.dtype).to(self.device).eval()
        self.revision = hub_revision(name)
        self.soft_prompt_encoder = soft_prompt_encoder.to(self.device).eval() if soft_prompt_encoder is not None else None

    @property
    def model(self) -> torch.nn.Module:
        """The loaded `transformers` model (used by KG embedding training)."""
        return self._model

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """The model's tokenizer."""
        return self._tokenizer

    def generate(self, prompt: Prompt) -> Generation:
        """Greedy-decode up to `max_new_tokens` and return only the newly generated text, thinking split off."""
        started = time.perf_counter()
        rendered = self.render(prompt)
        if prompt.soft_facts:
            inputs = self.soft_inputs(rendered, self._encode_facts(prompt))
            new_ids = greedy_decode(self._model, inputs, self.max_new_tokens, self.stop_ids())
            prompt_tokens, soft_tokens = inputs.token_ids.shape[1], inputs.soft_tokens
        else:
            new_ids, prompt_tokens = self._generate_from_text(rendered)
            soft_tokens = 0
        raw = self._tokenizer.decode(new_ids, skip_special_tokens=False)
        split = split_reasoning(raw, opened_in_prompt=opens_thinking(rendered))
        reasoning_tokens = tokenize_text(self._tokenizer, split.reasoning).shape[1] if split.reasoning else None
        return Generation(
            text=strip_special_tokens(split.answer, self._tokenizer.all_special_tokens),
            prompt_tokens=prompt_tokens,
            completion_tokens=len(new_ids),
            seconds=time.perf_counter() - started,
            reasoning=split.reasoning,
            reasoning_tokens=reasoning_tokens,
            soft_tokens=soft_tokens,
        )

    def render(self, prompt: Prompt, thinking: bool | None = None) -> str:
        """The prompt as text through the model's chat template, without a system role if the template rejects one."""
        try:
            return self._apply_chat_template(chat_messages(prompt, system_role=True), thinking)
        except TemplateError:
            return self._apply_chat_template(chat_messages(prompt, system_role=False), thinking)

    def soft_inputs(
        self, rendered: str, soft_vectors: torch.Tensor, target_ids: torch.Tensor | None = None
    ) -> SoftPromptInputs:
        """Embedded inputs for a rendered KG embedding prompt (and an optional training target)."""
        return build_soft_inputs(self._model, self._tokenizer, rendered, soft_vectors, pad_token_id(self._tokenizer), target_ids)

    def stop_ids(self) -> set[int]:
        """Token ids that end a reply: the tokenizer's and the generation config's end-of-sequence ids."""
        configured = self._model.generation_config.eos_token_id
        configured_ids = configured if isinstance(configured, list) else [configured]
        return {token_id for token_id in [self._tokenizer.eos_token_id, *configured_ids] if token_id is not None}

    def close(self) -> None:
        """Delete the model and release the device memory it used."""
        if self._model is None:
            return
        self._model = None
        self.soft_prompt_encoder = None
        gc.collect()
        empty_cache(self.device)

    def _generate_from_text(self, rendered: str) -> tuple[list[int], int]:
        """Greedy `generate` on a rendered text prompt; returns the new token ids and the prompt length."""
        input_ids = tokenize_text(self._tokenizer, rendered).to(self.device)
        with torch.no_grad():
            output = self._model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,  # greedy: unset the model's sampling defaults instead of ignoring them
                top_p=None,
                top_k=None,
                pad_token_id=pad_token_id(self._tokenizer),
            )
        prompt_tokens = input_ids.shape[1]
        return output[0, prompt_tokens:].tolist(), prompt_tokens

    def _encode_facts(self, prompt: Prompt) -> torch.Tensor:
        """Soft vectors of the prompt's facts from the soft-prompt encoder."""
        if self.soft_prompt_encoder is None:
            raise RuntimeError(f"{self.name}: the KG embedding condition needs a trained encoder (`kgfb train-kge`)")
        with torch.no_grad():
            return self.soft_prompt_encoder(prompt.soft_facts)

    def _apply_chat_template(self, messages: ChatMessages, thinking: bool | None) -> str:
        """The messages as text, ending with the assistant turn's opening; reasoning mode on or off."""
        return self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            date_string=CHAT_TEMPLATE_DATE,
            enable_thinking=self.thinking if thinking is None else thinking,
        )
