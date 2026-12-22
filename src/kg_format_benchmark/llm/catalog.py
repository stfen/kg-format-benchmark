"""Facts about known models: release date (for the contamination check) and whether they can reason.

A benchmark released before a model may be in that model's training data, so a run may only pair a
model with benchmarks released after it (see `pipeline.config`). Models not listed here need their
release date in the run config (`released:`).
"""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class ModelInfo:
    """Release date and capabilities of one Hugging Face model."""

    released: date
    supports_thinking: bool = False  # the chat template has an `enable_thinking` switch


QWEN3_5_RELEASE = date(2026, 3, 2)  # Hub repos created 2026-02-27/28, last commit 2026-03-02
GEMMA4_RELEASE = date(2026, 4, 2)  # Hub repos created 2026-03-02; public history starts 2026-04-02 ("Preparing for release!")
GEMMA4_QAT_RELEASE = date(2026, 6, 5)  # Hub repo created 2026-06-04 22:28 UTC; "Preparing for release!" 2026-06-05

KNOWN_MODELS: dict[str, ModelInfo] = {
    "Qwen/Qwen3.5-0.8B": ModelInfo(QWEN3_5_RELEASE, supports_thinking=True),
    "Qwen/Qwen3.5-2B": ModelInfo(QWEN3_5_RELEASE, supports_thinking=True),
    "Qwen/Qwen3.5-4B": ModelInfo(QWEN3_5_RELEASE, supports_thinking=True),
    "google/gemma-4-E2B-it": ModelInfo(GEMMA4_RELEASE, supports_thinking=True),
    "google/gemma-4-E4B-it": ModelInfo(GEMMA4_RELEASE, supports_thinking=True),
    # 4-bit weights (compressed-tensors format): a different model from the bf16 E4B, the fallback of phase 3 D2
    "google/gemma-4-E4B-it-qat-w4a16-ct": ModelInfo(GEMMA4_QAT_RELEASE, supports_thinking=True),
    "Qwen/Qwen2.5-0.5B-Instruct": ModelInfo(date(2024, 9, 19)),
    "Qwen/Qwen2.5-1.5B-Instruct": ModelInfo(date(2024, 9, 19)),
    "unsloth/Llama-3.2-1B-Instruct": ModelInfo(date(2024, 9, 25)),
    "allenai/OLMo-2-0425-1B-Instruct": ModelInfo(date(2025, 4, 30)),
}

DEFAULT_MODELS = ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it", "google/gemma-4-E4B-it")
