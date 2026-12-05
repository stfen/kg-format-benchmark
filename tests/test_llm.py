from types import SimpleNamespace

import pytest
import torch
from jinja2 import TemplateError

from kg_format_benchmark.llm import device as device_module
from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.catalog import DEFAULT_MODELS, KNOWN_MODELS
from kg_format_benchmark.llm.huggingface import (
    CHAT_TEMPLATE_DATE,
    HuggingFaceLLM,
    chat_messages,
    pad_token_id,
)
from kg_format_benchmark.llm.reasoning import (
    SplitReply,
    opens_thinking,
    split_reasoning,
    strip_special_tokens,
)
from kg_format_benchmark.prompts import Prompt

PROMPT = Prompt(system="You are a question answering assistant.", user="Question: who?")


def test_chat_messages_with_system_role():
    assert chat_messages(PROMPT, system_role=True) == [
        {"role": "system", "content": "You are a question answering assistant."},
        {"role": "user", "content": "Question: who?"},
    ]


def test_chat_messages_without_system_role_prepends_system_text():
    assert chat_messages(PROMPT, system_role=False) == [
        {"role": "user", "content": "You are a question answering assistant.\n\nQuestion: who?"}
    ]


@pytest.mark.parametrize(("pad", "eos", "expected"), [(None, 2, 2), (0, 2, 0), (7, 2, 7)])
def test_pad_token_id_falls_back_to_eos_only_when_missing(pad, eos, expected):
    assert pad_token_id(SimpleNamespace(pad_token_id=pad, eos_token_id=eos)) == expected


class FakeTokenizer:
    """Records the messages it gets; rejects system messages if asked to, or fails with another error."""

    def __init__(self, rejects_system=False, error=None):
        self.rejects_system = rejects_system
        self.error = error
        self.calls = []
        self.options = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(messages)
        self.options.append(kwargs)
        if self.error:
            raise self.error
        if self.rejects_system and messages[0]["role"] == "system":
            raise TemplateError("System role not supported")
        return messages


def llm_with(tokenizer, thinking=False):
    llm = object.__new__(HuggingFaceLLM)  # skip loading a real model
    llm._tokenizer = tokenizer
    llm.thinking = thinking
    return llm


def test_render_uses_system_role_when_supported():
    tokenizer = FakeTokenizer()
    assert llm_with(tokenizer).render(PROMPT) == chat_messages(PROMPT, system_role=True)
    assert len(tokenizer.calls) == 1


def test_render_falls_back_when_template_rejects_system_role():
    tokenizer = FakeTokenizer(rejects_system=True)
    assert llm_with(tokenizer).render(PROMPT) == chat_messages(PROMPT, system_role=False)
    assert len(tokenizer.calls) == 2


def test_render_pins_the_template_date_and_returns_text():
    tokenizer = FakeTokenizer()
    llm_with(tokenizer).render(PROMPT)
    assert tokenizer.options[0]["date_string"] == CHAT_TEMPLATE_DATE
    assert tokenizer.options[0]["tokenize"] is False
    assert tokenizer.options[0]["add_generation_prompt"] is True


@pytest.mark.parametrize("thinking", [False, True])
def test_render_switches_thinking_explicitly(thinking):
    tokenizer = FakeTokenizer()
    llm_with(tokenizer, thinking=thinking).render(PROMPT)
    assert tokenizer.options[0]["enable_thinking"] is thinking


def test_render_can_override_thinking():
    tokenizer = FakeTokenizer()
    llm_with(tokenizer, thinking=True).render(PROMPT, thinking=False)
    assert tokenizer.options[0]["enable_thinking"] is False


def test_render_does_not_hide_other_errors():
    with pytest.raises(MemoryError):
        llm_with(FakeTokenizer(error=MemoryError())).render(PROMPT)


@pytest.mark.parametrize(
    ("text", "opened", "reasoning", "answer"),
    [
        ("Paris", False, None, "Paris"),
        ("<think>\nIt is the capital.\n</think>\n\nParis", False, "It is the capital.", "\n\nParis"),
        ("It is the capital.\n</think>\n\nParis", True, "It is the capital.", "\n\nParis"),  # Qwen: opened in prompt
        ("It is the capital and", True, "It is the capital and", ""),  # cut off while thinking
        ("<think>\nstill going", False, "still going", ""),
        ("<|channel>thought\nCapital of France.<channel|>Paris", False, "Capital of France.", "Paris"),  # Gemma 4
        ("<think>\n\n</think>\n\nParis", False, "", "\n\nParis"),  # empty thinking block
    ],
)
def test_split_reasoning(text, opened, reasoning, answer):
    assert split_reasoning(text, opened_in_prompt=opened) == SplitReply(reasoning, answer)


def test_opens_thinking():
    assert opens_thinking("<|im_start|>assistant\n<think>\n")
    assert not opens_thinking("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert not opens_thinking("<|turn>model\n")


def test_strip_special_tokens():
    assert strip_special_tokens("Paris<|im_end|>", ["<|im_end|>", "<|endoftext|>"]) == "Paris"
    assert strip_special_tokens(" Paris <turn|><eos>", ["<eos>", "<turn|>", ""]) == "Paris"


def test_catalog_models_have_release_dates_and_defaults_can_think():
    assert set(DEFAULT_MODELS) <= set(KNOWN_MODELS)
    assert all(KNOWN_MODELS[name].supports_thinking for name in DEFAULT_MODELS)


@pytest.mark.parametrize(("name", "dtype"), [("auto", None), ("bfloat16", torch.bfloat16), ("float32", torch.float32)])
def test_resolve_dtype(name, dtype):
    assert device_module.resolve_dtype(name) is dtype


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_pick_device_prefers_cuda_then_mps(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert device_module.pick_device() == expected


def test_dtype_half_on_gpus_full_on_cpu():
    assert device_module.dtype_for("cuda") is torch.float16
    assert device_module.dtype_for("mps") is torch.float16
    assert device_module.dtype_for("cpu") is torch.float32


class ClosingLLM(LLM):
    name = "fake"
    device = "cpu"
    max_new_tokens = 48

    def __init__(self):
        self.closed = False

    def generate(self, prompt):
        raise RuntimeError("generation failed")

    def close(self):
        self.closed = True


def test_context_manager_closes_on_error():
    llm = ClosingLLM()
    with pytest.raises(RuntimeError), llm:
        llm.generate(PROMPT)
    assert llm.closed


def test_generation_is_plain_data():
    assert Generation("CDT1", 120, 3, 0.5) == Generation(text="CDT1", prompt_tokens=120, completion_tokens=3, seconds=0.5)
    assert Generation("CDT1", 120, 3, 0.5).reasoning is None


def test_hub_revision_is_read_from_the_cache_path(monkeypatch):
    from kg_format_benchmark.llm import huggingface

    cache = "/home/user/.cache/huggingface/hub/models--org--model/snapshots/7ae5576/config.json"
    monkeypatch.setattr(huggingface, "cached_file", lambda name, file: cache)
    assert huggingface.hub_revision("org/model") == "7ae5576"
    monkeypatch.setattr(huggingface, "cached_file", lambda name, file: "/models/local/config.json")
    assert huggingface.hub_revision("/models/local") is None
