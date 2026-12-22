"""Greedy equivalence of the per-layer-embedding offload (backlog T02, decision D2), for a human on a GPU station.

Loads `google/gemma-4-E4B-it` twice, one model at a time: once with `offload: per_layer_embeddings` on the GPU, once
without offload on the reference device, and greedy-decodes the same 20 fixed no-thinking prompts with both.

    uv run python scripts/check_offload.py --reference-device cpu    # 12 GB GPU: the reference runs on the CPU
    uv run python scripts/check_offload.py --reference-device cuda   # GPU with >= 18 GB: both runs on the GPU

With a CPU reference a differing reply can also come from CPU vs GPU kernels, not from the offload; the GPU reference
isolates the offload. Needs ~16 GB of free RAM (the model is loaded on the CPU first) and downloads ~16 GB of weights.
Writes both replies of every prompt to `--output`, prints the differing prompts, peak VRAM and tokens/s, and exits
with 1 if any reply differs.
"""

import argparse
import json
import sys
from itertools import cycle, zip_longest
from pathlib import Path

import torch

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import HuggingFaceLLM
from kg_format_benchmark.llm.device import Offload
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.prompts import Prompt, build_prompt

MODEL = "google/gemma-4-E4B-it"
PROMPT_COUNT = 20


def fixed_prompts(slices_dir: Path, count: int) -> list[tuple[str, Prompt]]:
    """`count` prompts: questions round-robin over the default benchmarks' slices, conditions cycling over every one."""
    slices = [read_slice(slices_dir / f"{name}.jsonl") for name in DEFAULT_BENCHMARKS]
    questions = [question for group in zip_longest(*slices) for question in group if question is not None]
    return [
        (f"{question.id}/{condition}", build_prompt(question, condition))
        for question, condition in zip(questions[:count], cycle(Condition), strict=False)
    ]


def generate_all(prompts: list[tuple[str, Prompt]], device: str, dtype: str, offload: Offload | None) -> dict[str, str]:
    """Load the model, greedy-decode every prompt without thinking, print peak VRAM and tokens/s, and free the model."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    replies: dict[str, str] = {}
    tokens, seconds = 0, 0.0
    with HuggingFaceLLM(MODEL, device=device, dtype=dtype, offload=offload) as llm:
        for key, prompt in prompts:
            generation = llm.generate(prompt)
            replies[key] = generation.text
            tokens += generation.completion_tokens
            seconds += generation.seconds
        peak = f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device == "cuda" else "n/a"
        print(f"{device}, offload={offload}: peak VRAM {peak}, {tokens / seconds:.1f} tokens/s", flush=True)
    return replies


def main() -> int:
    """Run both configurations, write the replies side by side and report the prompts whose replies differ."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    parser.add_argument("--output", type=Path, default=Path("runs/offload_check.jsonl"))
    args = parser.parse_args()

    prompts = fixed_prompts(args.slices_dir, PROMPT_COUNT)
    offloaded = generate_all(prompts, "cuda", args.dtype, "per_layer_embeddings")
    reference = generate_all(prompts, args.reference_device, args.dtype, None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as output:
        for key, _prompt in prompts:
            row = {"prompt": key, "offloaded": offloaded[key], "reference": reference[key]}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    differing = [key for key, _prompt in prompts if offloaded[key] != reference[key]]
    for key in differing:
        print(f"differs: {key}: {offloaded[key]!r} vs {reference[key]!r}")
    print(f"{len(prompts) - len(differing)}/{len(prompts)} identical replies ({args.dtype}); written to {args.output}")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
