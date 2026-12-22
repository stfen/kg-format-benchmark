"""The decoding backends a run can use (`generation.backend` in the config); one backend for a whole campaign."""

from collections.abc import Callable
from typing import Literal

from kg_format_benchmark.llm.base import LLM
from kg_format_benchmark.llm.batched import BatchedHuggingFaceLLM
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM
from kg_format_benchmark.llm.vllm_backend import VllmLLM

type Backend = Literal["hf", "hf_batched", "vllm"]

# hf: one prompt per `generate` call · hf_batched: left-padded batches · vllm: vLLM engine (imported when loaded)
BACKENDS: dict[Backend, Callable[..., LLM]] = {
    "hf": HuggingFaceLLM,
    "hf_batched": BatchedHuggingFaceLLM,
    "vllm": VllmLLM,
}
