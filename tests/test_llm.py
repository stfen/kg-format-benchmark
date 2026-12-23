import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from jinja2 import TemplateError

from kg_format_benchmark.llm import device as device_module
from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.catalog import DEFAULT_MODELS, KNOWN_MODELS
from kg_format_benchmark.llm.huggingface import (
    CHAT_TEMPLATE_DATE,
    PREFILL_CHUNK_TOKENS,
    HuggingFaceLLM,
    chat_messages,
    pad_token_id,
)
from kg_format_benchmark.llm.reasoning_split import (
    SplitReply,
    opens_thinking,
    split_reasoning,
    strip_special_tokens,
)
from kg_format_benchmark.pipeline.config import load_config
from kg_format_benchmark.prompts import Prompt

CONFIGS = Path(__file__).parent.parent / "configs"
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
    assert pad_token_id(SimpleNamespace(pad_token_id=pad, eos_token_id=eos)) == expected  # pyright: ignore[reportArgumentType]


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


@pytest.mark.parametrize(("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_pick_device_prefers_cuda_then_mps(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert device_module.pick_device() == expected


def test_dtype_bfloat16_on_cuda_half_on_mps_full_on_cpu():
    assert device_module.dtype_for("cuda") is torch.bfloat16
    assert device_module.dtype_for("mps") is torch.float16
    assert device_module.dtype_for("cpu") is torch.float32


@pytest.mark.parametrize(
    ("name", "device", "dtype"),
    [("auto", "cuda", torch.bfloat16), ("auto", "cpu", torch.float32), ("float16", "cuda", torch.float16)],
)
def test_effective_dtype_is_the_configured_one_else_the_device_default(name, device, dtype):
    assert device_module.effective_dtype(name, device) is dtype


GEMMA4_MODULES = [  # module names of `google/gemma-4-E4B-it` as loaded by AutoModelForCausalLM (shortened)
    "",
    "model",
    "model.language_model",
    "model.language_model.embed_tokens",
    "model.language_model.embed_tokens_per_layer",
    "model.language_model.layers.0.per_layer_projection",
    "model.language_model.per_layer_model_projection",
    "lm_head",
]


def test_offload_device_map_without_offload_puts_everything_on_the_device():
    assert device_module.offload_device_map(GEMMA4_MODULES, "cuda", None) == {"": "cuda"}


def test_offload_device_map_keeps_only_the_per_layer_embedding_table_on_the_cpu():
    assert device_module.offload_device_map(GEMMA4_MODULES, "cuda", "per_layer_embeddings") == {
        "": "cuda",
        "model.language_model.embed_tokens_per_layer": "cpu",
    }


def test_offload_device_map_rejects_a_model_without_per_layer_embeddings():
    with pytest.raises(ValueError, match="embed_tokens_per_layer"):
        device_module.offload_device_map(["", "model", "model.embed_tokens", "lm_head"], "cuda", "per_layer_embeddings")


def test_image_and_audio_encoders_always_stay_on_the_cpu():
    modules = [*GEMMA4_MODULES, "model.vision_tower", "model.audio_tower", "model.vision_tower.encoder"]
    expected = {"": "cuda", "model.vision_tower": "cpu", "model.audio_tower": "cpu"}
    assert device_module.offload_device_map(modules, "cuda", None) == expected
    assert device_module.offload_device_map(modules, "cuda", "per_layer_embeddings") == expected | {
        "model.language_model.embed_tokens_per_layer": "cpu"
    }


def tiny_gemma4():
    """A randomly initialised two-layer Gemma 4 text model with per-layer embeddings (nothing downloaded)."""
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    config = Gemma4TextConfig(
        vocab_size=64,
        vocab_size_per_layer_input=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hidden_size_per_layer_input=8,
        num_kv_shared_layers=0,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=16,
    )
    torch.manual_seed(0)
    return Gemma4ForCausalLM(config).eval()


def test_offloaded_per_layer_embeddings_give_the_same_greedy_tokens():
    device = device_module.pick_device()  # crosses devices on a GPU, else checks the hooks on the CPU only
    model = tiny_gemma4()
    module_names = [name for name, _module in model.named_modules()]
    prompt = torch.tensor([[1, 5, 7, 9, 11]], device=device)

    reference = device_module.place_modules(copy.deepcopy(model), device_module.offload_device_map(module_names, device, None))
    offloaded = device_module.place_modules(model, device_module.offload_device_map(module_names, device, "per_layer_embeddings"))

    assert offloaded.get_submodule("model.embed_tokens_per_layer").weight.device.type == "cpu"
    assert offloaded.get_submodule("model.embed_tokens").weight.device.type == torch.device(device).type
    with torch.no_grad():
        expected = reference.generate(prompt, max_new_tokens=12, do_sample=False)  # pyright: ignore[reportCallIssue]
        produced = offloaded.generate(prompt, max_new_tokens=12, do_sample=False)  # pyright: ignore[reportCallIssue]
    assert torch.equal(produced, expected)


def tiny_qwen3_5():
    """A randomly initialised two-layer Qwen3.5 text model: one linear and one full attention layer."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(config).eval()


@pytest.mark.parametrize("build_model", [tiny_gemma4, tiny_qwen3_5])
@pytest.mark.parametrize("padding", [0, 70])  # left padding of the first row, as in `hf_batched`
def test_reading_a_prompt_in_pieces_gives_the_same_reply(build_model, padding):
    model = build_model()
    prompts = torch.randint(1, 64, (2, 300), generator=torch.Generator().manual_seed(0))
    attention_mask = torch.ones_like(prompts)
    prompts[0, :padding], attention_mask[0, :padding] = 0, 0
    whole, pieces = (
        model.generate(
            prompts,
            attention_mask=attention_mask,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=0,
            prefill_chunk_size=chunk_size,
            return_dict_in_generate=True,
            output_logits=True,
        )
        for chunk_size in (None, 128)
    )
    assert torch.equal(whole.sequences, pieces.sequences)
    assert torch.allclose(torch.stack(whole.logits), torch.stack(pieces.logits), atol=1e-4)


def test_generation_reads_long_prompts_in_pieces():
    llm = object.__new__(HuggingFaceLLM)
    llm._tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=63)  # pyright: ignore[reportAttributeAccessIssue]
    llm._model = tiny_qwen3_5()
    lengths: list[int] = []
    llm._model.model.register_forward_pre_hook(
        lambda _module, _inputs, kwargs: lengths.append(kwargs["input_ids"].shape[1]), with_kwargs=True
    )
    prompt = torch.ones((1, PREFILL_CHUNK_TOKENS + 100), dtype=torch.long)
    llm._greedy(prompt, torch.ones_like(prompt), 2, {63}, None)
    assert lengths[:2] == [PREFILL_CHUNK_TOKENS, 100]


def tiny_multimodal_gemma4():
    """The tiny Gemma 4 with an image encoder, which `transformers` registers before the language model."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4VisionConfig

    vision = Gemma4VisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8
    )
    torch.manual_seed(0)
    config = Gemma4Config(text_config=tiny_gemma4().config, vision_config=vision, audio_config=None)
    return Gemma4ForConditionalGeneration(config).eval()


@pytest.mark.parametrize("offload", [None, "per_layer_embeddings"])
def test_a_model_with_an_image_encoder_on_the_cpu_generates_on_the_main_device(offload):
    device = device_module.pick_device()
    model = tiny_multimodal_gemma4()
    prompt = torch.tensor([[1, 5, 7, 9, 11]])
    with torch.no_grad():
        expected = model.generate(prompt, max_new_tokens=8, do_sample=False)  # pyright: ignore[reportAttributeAccessIssue]
    names = [name for name, _module in model.named_modules()]
    placed = device_module.place_modules(model, device_module.offload_device_map(names, device, offload))
    with torch.no_grad():
        produced = placed.generate(prompt.to(device), max_new_tokens=8, do_sample=False)  # pyright: ignore[reportCallIssue]
    assert torch.equal(produced.cpu(), expected)


def test_the_model_device_is_the_main_device_although_the_image_encoder_comes_first():
    model = tiny_multimodal_gemma4()
    assert next(name for name, _parameter in model.named_parameters()).startswith("model.vision_tower")
    names = [name for name, _module in model.named_modules()]
    placed = device_module.place_modules(model, device_module.offload_device_map(names, "meta", "per_layer_embeddings"))
    assert next(placed.parameters()).device.type == "meta"  # what `transformers` takes for the model's device
    assert next(placed.get_submodule("model.vision_tower").parameters()).device.type == "cpu"


def test_catalog_has_the_phase_3_models_and_the_qat_fallback_older_than_every_benchmark():
    from kg_format_benchmark.benchmarks import BENCHMARKS, DEFAULT_BENCHMARKS

    assert set(DEFAULT_MODELS) == {
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-4B",
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B-it",
    }
    qat = KNOWN_MODELS["google/gemma-4-E4B-it-qat-w4a16-ct"]
    assert qat.supports_thinking
    assert all(BENCHMARKS[name].released > qat.released for name in DEFAULT_BENCHMARKS)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.name)
def test_configs_load_and_pass_the_contamination_check(path):
    assert load_config(path).models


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
