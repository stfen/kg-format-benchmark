"""Check the per-layer-embedding offload of Gemma 4 E4B on a GPU station (decisions D2, D17).

The offloaded table is only looked up and scaled, so the offload cannot change a reply if, for every token id,
the offloaded lookup (CPU, then copied to the GPU) is bit-identical to the same lookup done on the GPU, which is
what the model computes without offload. This script loads the model as a run does (`offload:
per_layer_embeddings`) and checks exactly that over the whole vocabulary, without needing the GPU memory for the
model without offload. It then greedy-decodes 20 fixed no-thinking prompts and prints peak VRAM and tokens/s.

    uv run python scripts/check_offload.py

Needs ~16 GB of free RAM (the model is loaded on the CPU first) and downloads ~16 GB of weights. Exits with 1 if any
token id's lookup differs.
"""

import argparse
import sys
from itertools import cycle, zip_longest
from pathlib import Path

import torch

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import HuggingFaceLLM
from kg_format_benchmark.llm.device import PER_LAYER_EMBEDDING_MODULE
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.verbalization import read_templates, verbalization_path
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation, Variant, materialize
from kg_format_benchmark.prompts import Prompt, build_prompt

MODEL = "google/gemma-4-E4B-it"
PROMPT_COUNT = 20
CHUNK = 4096  # token ids per lookup comparison
VARIANT = Variant(0, FILL_TO_40, Ablation.NONE.value)


def fixed_prompts(slices_dir: Path, verbalization_dir: Path, count: int) -> list[Prompt]:
    """`count` main-grid prompts: questions round-robin over the default benchmarks, conditions cycling over every one."""
    templates = {name: read_templates(verbalization_path(verbalization_dir, name)) for name in DEFAULT_BENCHMARKS}
    slices = [[(name, question) for question in read_slice(slices_dir / f"{name}.jsonl")] for name in DEFAULT_BENCHMARKS]
    questions = [item for group in zip_longest(*slices) for item in group if item is not None]
    return [
        build_prompt(question, condition, TripleOrder.AS_BUILT, materialize(question, VARIANT), VARIANT.seed, templates[name])
        for (name, question), condition in zip(questions[:count], cycle(Condition), strict=False)
    ]


def differing_ids(table: torch.nn.Module, device: str) -> list[int]:
    """Token ids whose offloaded lookup differs from a lookup on `device`; the table is hooked to run on the CPU."""
    weight = table.get_parameter("weight")
    scale = table.get_buffer("embed_scale")
    differing: list[int] = []
    with torch.no_grad():
        for start in range(0, weight.shape[0], CHUNK):
            ids = torch.arange(start, min(start + CHUNK, weight.shape[0]), device=device)
            offloaded = table(ids)
            on_device = weight[ids.cpu()].to(device) * scale.to(device).to(weight.dtype)
            differing += (ids[(offloaded != on_device).any(dim=-1)]).tolist()
    return differing


def main() -> int:
    """Check every token id's lookup, then measure peak VRAM and tokens/s on the fixed prompts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    parser.add_argument("--verbalization-dir", type=Path, default=Path("data/verbalization"))
    args = parser.parse_args()

    torch.cuda.reset_peak_memory_stats()
    with HuggingFaceLLM(MODEL, device="cuda", dtype="bfloat16", offload="per_layer_embeddings") as llm:
        model = llm._model  # the loaded transformers model, with the run's device placement
        table = next(module for name, module in model.named_modules() if name.endswith(PER_LAYER_EMBEDDING_MODULE))
        differing = differing_ids(table, "cuda")
        print(f"per-layer embedding lookup: {len(differing)} of {table.get_parameter('weight').shape[0]} token ids differ")

        tokens, seconds = 0, 0.0
        for prompt in fixed_prompts(args.slices_dir, args.verbalization_dir, PROMPT_COUNT):
            generation = llm.generate(prompt)
            tokens += generation.completion_tokens or 0
            seconds += generation.seconds
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {tokens / seconds:.1f} tokens/s")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
