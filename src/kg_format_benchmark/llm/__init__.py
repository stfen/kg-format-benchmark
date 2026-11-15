"""Language-model backends: load a model, answer prompts with greedy decoding, free its memory."""

from kg_format_benchmark.llm.base import LLM, Generation
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM

DEFAULT_MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "unsloth/Llama-3.2-1B-Instruct",  # ungated mirror of meta-llama/Llama-3.2-1B-Instruct
    "allenai/OLMo-2-0425-1B-Instruct",
)

__all__ = ["DEFAULT_MODELS", "LLM", "Generation", "HuggingFaceLLM"]
