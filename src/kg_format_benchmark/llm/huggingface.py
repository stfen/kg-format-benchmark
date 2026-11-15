"""LLM backend running Hugging Face `transformers` models locally."""

import gc
import time
from pathlib import Path

import torch
from jinja2 import TemplateError
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedTokenizerBase,
)
from transformers.utils import cached_file

from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.device import dtype_for, empty_cache, pick_device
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
    """A causal LM from the Hugging Face Hub, loaded on one device, answering one prompt at a time."""

    def __init__(self, name: str, device: str | None = None, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS):
        """Download (first time only) and load the model `name`; `device` defaults to `pick_device()`."""
        self.name = name
        self.device = device or pick_device()
        self.max_new_tokens = max_new_tokens
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        self._model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype_for(self.device)).to(self.device).eval()
        self.revision = hub_revision(name)

    def generate(self, prompt: Prompt) -> Generation:
        """Greedy-decode up to `max_new_tokens` and return only the newly generated text."""
        started = time.perf_counter()
        inputs = self._encode(prompt).to(self.device)
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,  # greedy: unset the model's sampling defaults instead of ignoring them
                top_p=None,
                top_k=None,
                pad_token_id=pad_token_id(self._tokenizer),
            )
        prompt_tokens = inputs["input_ids"].shape[1]
        text = self._tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True).strip()
        return Generation(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=output.shape[1] - prompt_tokens,
            seconds=time.perf_counter() - started,
        )

    def close(self) -> None:
        """Delete the model and release the device memory it used."""
        if self._model is None:
            return
        self._model = None
        gc.collect()
        empty_cache(self.device)

    def _encode(self, prompt: Prompt) -> BatchEncoding:
        """Apply the model's chat template, without a system role if the template rejects one."""
        try:
            return self._apply_chat_template(chat_messages(prompt, system_role=True))
        except TemplateError:
            return self._apply_chat_template(chat_messages(prompt, system_role=False))

    def _apply_chat_template(self, messages: ChatMessages) -> BatchEncoding:
        """Token ids (and attention mask) of the messages, ending with the assistant turn's opening."""
        return self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            date_string=CHAT_TEMPLATE_DATE,
        )
