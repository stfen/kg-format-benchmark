"""Measure the decoding backends on a GPU station: throughput, memory and equivalence with `hf` (card T05).

For every model x backend x batch size (`hf` always decodes one prompt at a time):

- Throughput: tokens/s and peak VRAM for one batch of `--prompt-tokens`-token slice prompts, each forced to generate
  `--completion-tokens` tokens (greedy, end of sequence ignored, no loop guard: pure decoding speed).
- Equivalence against `hf`, the current backend: exact match of the greedy no-thinking replies to `--plain-prompts`
  main-grid slice prompts and their Hits@1 difference; for the first `--thinking-prompts` of them, thinking on
  (budget forcing and loop guard as in a run), whether trace and answer are identical and the first token where the
  thinking diverges. The thinking replies also give the effective tokens/s of a run, loop guard included.
- Whether `transformers` logged that it falls back to its slow PyTorch path for Qwen3.5's linear-attention layers
  (`flash-linear-attention`, `causal-conv1d` missing). It logs that once per process, at the first Qwen3.5 model.

Prints a Markdown table and appends one JSON line per result and per reply to `--output`.

    uv run python scripts/bench_throughput.py                                      # hf and hf_batched, 5 models
    uv run python scripts/bench_throughput.py --models Qwen/Qwen3.5-0.8B --batch-sizes 4 --thinking-prompts 3

vLLM pins an older torch than this project, so it runs from its own environment, against the `hf` replies that an
earlier run wrote (see the T05a report for the setup). With `--reference`, every backend, `hf` included, is compared
with that file's `hf` replies; that is also how `hf` with the fast kernels installed is compared with `hf` without:

    .venv-vllm/bin/python scripts/bench_throughput.py --backends vllm --reference runs/throughput/<earlier run>.jsonl
"""

import argparse
import importlib.metadata
import json
import logging
import platform
import re
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import cycle, zip_longest
from pathlib import Path
from typing import Any

import torch

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS
from kg_format_benchmark.benchmarks.jsonl import read_slice
from kg_format_benchmark.llm import LLM, Generation
from kg_format_benchmark.llm.backends import BACKENDS, Backend
from kg_format_benchmark.llm.batched import left_pad
from kg_format_benchmark.llm.catalog import DEFAULT_MODELS
from kg_format_benchmark.llm.huggingface import PREFILL_CHUNK_TOKENS, HuggingFaceLLM, pad_token_id, tokenize_text
from kg_format_benchmark.llm.vllm_backend import VllmLLM
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation, Variant, materialize
from kg_format_benchmark.pipeline.canary import prompt_sha256
from kg_format_benchmark.prompts import Prompt, build_prompt
from kg_format_benchmark.scoring import score

VARIANT = Variant(0, FILL_TO_40, Ablation.NONE.value)
CONDITIONS = [condition for condition in Condition if condition is not Condition.NATURAL_LANGUAGE]  # needs templates (T08b)
OFFLOAD = {"google/gemma-4-E4B-it": "per_layer_embeddings"}  # as in configs/full.yaml (D17)
SLOW_PATH = re.compile(r"falling back to its reference PyTorch implementation|fast path", re.IGNORECASE)
WARM_UP_TOKENS = 8
GIB = 2**30


@dataclass(frozen=True)
class SlicePrompt:
    """A main-grid prompt of one slice question, with the question for scoring."""

    question: Question
    condition: Condition
    prompt: Prompt


class LogCapture(logging.Handler):
    """Keeps the message of every warning logged to the logger it is added to."""

    def __init__(self):
        """Capture warnings and above."""
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep the record's message."""
        self.messages.append(record.getMessage())


def slice_prompts(slices_dir: Path, count: int) -> list[SlicePrompt]:
    """`count` prompts: questions round-robin over the default benchmarks, conditions cycling (variant s0, as built)."""
    slices = [read_slice(slices_dir / f"{name}.jsonl") for name in DEFAULT_BENCHMARKS]
    questions = [question for group in zip_longest(*slices) for question in group if question is not None]
    if len(questions) < count:
        raise ValueError(f"the slices hold {len(questions)} questions, fewer than the {count} prompts asked for")
    return [
        SlicePrompt(
            question,
            condition,
            build_prompt(question, condition, TripleOrder.AS_BUILT, materialize(question, VARIANT), VARIANT.seed),
        )
        for question, condition in zip(questions[:count], cycle(CONDITIONS), strict=False)
    ]


def fixed_length_rows(token_lists: Sequence[Sequence[int]], length: int, rows: int) -> list[list[int]]:
    """`rows` prompts of exactly `length` token ids; row `i` starts with prompt `i`, then the next ones until long enough."""
    result: list[list[int]] = []
    for row in range(rows):
        ids: list[int] = []
        offset = row
        while len(ids) < length:
            ids += token_lists[offset % len(token_lists)]
            offset += 1
        result.append(ids[:length])
    return result


def first_divergence(reference: Sequence[int], candidate: Sequence[int]) -> int | None:
    """The first position where two token id sequences differ (the shorter length if one is a prefix); None if equal."""
    if list(reference) == list(candidate):
        return None
    differing = (index for index, (left, right) in enumerate(zip(reference, candidate, strict=False)) if left != right)
    return next(differing, min(len(reference), len(candidate)))


def load(backend: Backend, model: str) -> HuggingFaceLLM:
    """Load `model` with `backend` and the run defaults (greedy, answer and thinking budgets, loop guard)."""
    settings: dict[str, Any] = {"offload": OFFLOAD[model]} if model in OFFLOAD else {}
    llm = BACKENDS[backend](model, **settings)
    if not isinstance(llm, HuggingFaceLLM):  # every backend renders and tokenizes as HuggingFaceLLM does
        raise TypeError(f"{backend} is no HuggingFaceLLM")
    return llm


def forced_decode(llm: HuggingFaceLLM, rows: list[list[int]], tokens: int) -> None:
    """Greedy-decode exactly `tokens` new tokens for every row in one batch, ignoring end-of-sequence tokens."""
    if isinstance(llm, VllmLLM):
        llm._decode(rows, tokens, set())
        return
    pad_id = pad_token_id(llm._tokenizer)
    input_ids, attention_mask = left_pad(rows, pad_id)
    with torch.no_grad():
        llm._model.generate(
            input_ids=input_ids.to(llm.device),
            attention_mask=attention_mask.to(llm.device),
            max_new_tokens=tokens,
            min_new_tokens=tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            prefill_chunk_size=PREFILL_CHUNK_TOKENS,
        )


def memory(device: str) -> dict[str, float | None]:
    """Peak memory torch allocated in this process and memory in use on the whole GPU, in GiB (CUDA only).

    vLLM allocates in its own engine process, so for it only the GPU-wide number counts.
    """
    if not device.startswith("cuda"):
        return {"peak_allocated_gib": None, "gpu_used_gib": None}
    free, total = torch.cuda.mem_get_info()
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB, "gpu_used_gib": (total - free) / GIB}


def throughput(llm: HuggingFaceLLM, rows: list[list[int]], tokens: int) -> dict[str, Any]:
    """Tokens/s and memory of one batch of `rows` forced to `tokens` new tokens each, after a short warm-up batch."""
    forced_decode(llm, rows, WARM_UP_TOKENS)
    if llm.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    forced_decode(llm, rows, tokens)
    seconds = time.perf_counter() - started
    return {"tokens_per_second": len(rows) * tokens / seconds, "throughput_seconds": seconds, **memory(llm.device)}


def replies(llm: LLM, prompts: Sequence[SlicePrompt], thinking: bool) -> list[Generation]:
    """The backend's replies to the prompts in one `generate_batch` call, with thinking on or off.

    Switching `thinking` on a loaded model is what loading it again with `thinking` would do: the weights are the
    same, only the chat template and budget forcing change.
    """
    llm.thinking = thinking
    return llm.generate_batch([slice_prompt.prompt for slice_prompt in prompts])


def reply_records(
    common: dict[str, Any], prompts: Sequence[SlicePrompt], generations: Sequence[Generation], thinking: bool
) -> list[dict[str, Any]]:
    """One JSON record per reply: where it came from, the reply, its strict Hits@1 and its cost."""
    return [
        common
        | {
            "kind": "reply",
            "thinking": thinking,
            "index": index,
            "question_id": slice_prompt.question.id,
            "condition": slice_prompt.condition.value,
            "prompt_sha256": prompt_sha256(slice_prompt.prompt),
            "text": generation.text,
            "reasoning": generation.reasoning,
            "thinking_stop": generation.thinking_stop,
            "hits_at_1": score(generation.text, slice_prompt.question).hits_at_1,
            "completion_tokens": generation.completion_tokens,
            "seconds": generation.seconds,
        }
        for index, (slice_prompt, generation) in enumerate(zip(prompts, generations, strict=True))
    ]


def read_reference(path: Path, model: str, prompts: Sequence[SlicePrompt], thinking_count: int) -> list[dict[str, Any]]:
    """The `hf` reply records of `model` from an earlier output file; fails if they were made from other prompts."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    found = {
        (record["thinking"], record["index"]): record
        for record in records
        if record.get("kind") == "reply" and record["backend"] == "hf" and record["model"] == model
    }
    wanted = [(False, index) for index in range(len(prompts))] + [(True, index) for index in range(thinking_count)]
    if any(key not in found or found[key].get("prompt_sha256") != prompt_sha256(prompts[key[1]].prompt) for key in wanted):
        raise ValueError(f"{path} has no hf replies of {model} to these prompts (same slices and counts?)")
    return [found[key] for key in wanted]


def equivalence(reference: Sequence[dict[str, Any]], candidate: Sequence[dict[str, Any]], llm: HuggingFaceLLM) -> dict[str, Any]:
    """Compare the candidate backend's reply records with the `hf` ones to the same prompts (in the same order).

    Thinking traces are compared as token ids of the decoded thinking text, re-tokenized with the model's tokenizer.
    """
    plain = [(left, right) for left, right in zip(reference, candidate, strict=True) if not left["thinking"]]
    thought = [(left, right) for left, right in zip(reference, candidate, strict=True) if left["thinking"]]
    divergences: list[int | None] = []
    for left, right in thought:
        left_ids, right_ids = (tokenize_text(llm._tokenizer, record["reasoning"] or "")[0].tolist() for record in (left, right))
        right["first_diverging_token"] = first_divergence(left_ids, right_ids)
        divergences.append(right["first_diverging_token"])
    diverged = [position for position in divergences if position is not None]
    return {
        "exact_match": sum(left["text"] == right["text"] for left, right in plain) / len(plain),
        "hits_at_1_difference_points": 100 * sum(right["hits_at_1"] - left["hits_at_1"] for left, right in plain) / len(plain),
        "thinking_identical": sum(
            position is None and left["text"] == right["text"]
            for position, (left, right) in zip(divergences, thought, strict=True)
        ),
        "thinking_compared": len(thought),
        "median_first_diverging_token": statistics.median(diverged) if diverged else None,
    }


def effective_speed(records: Sequence[dict[str, Any]]) -> float | None:
    """Generated tokens per second over the thinking replies (budget forcing and loop guard included)."""
    seconds = sum(record["seconds"] for record in records if record["thinking"])
    return sum(record["completion_tokens"] for record in records if record["thinking"]) / seconds if seconds else None


def table(results: Sequence[dict[str, Any]]) -> str:
    """The results as a Markdown table, one row per model x backend x batch size."""
    columns = [
        ("model", "model"),
        ("backend", "backend"),
        ("batch_size", "batch"),
        ("tokens_per_second", "tokens/s"),
        ("peak_allocated_gib", "peak alloc GiB"),
        ("gpu_used_gib", "GPU used GiB"),
        ("exact_match", "exact match"),
        ("hits_at_1_difference_points", "ΔHits@1 (pts)"),
        ("thinking_identical", "thinking identical"),
        ("median_first_diverging_token", "median first divergence"),
        ("thinking_tokens_per_second", "thinking tokens/s"),
        ("slow_path", "slow path logged"),
        ("error", "error"),
    ]

    def cell(value: Any) -> str:
        """A table cell: floats rounded, missing values as a dash."""
        if value is None:
            return "-"
        return f"{value:.3g}" if isinstance(value, float) else str(value).replace("|", "/")

    lines = ["| " + " | ".join(title for _key, title in columns) + " |", "|" + "---|" * len(columns)]
    for result in results:
        thinking = f"{result['thinking_identical']}/{result['thinking_compared']}" if "thinking_identical" in result else None
        values = [thinking if key == "thinking_identical" else result.get(key) for key, _title in columns]
        lines.append("| " + " | ".join(cell(value) for value in values) + " |")
    return "\n".join(lines)


def environment(args: argparse.Namespace) -> dict[str, Any]:
    """What the measurements depend on besides the code: host, GPU, package versions and the script's arguments."""
    versions = {}
    for package in ("torch", "transformers", "vllm", "flash-linear-attention", "causal-conv1d"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "kind": "environment",
        "host": platform.node(),
        "started": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "versions": versions,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


def parse_arguments() -> argparse.Namespace:
    """The command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--backends", nargs="+", choices=list(BACKENDS), default=["hf", "hf_batched"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 8, 16], help="for the batching backends")
    parser.add_argument("--prompt-tokens", type=int, default=700)
    parser.add_argument("--completion-tokens", type=int, default=4096)
    parser.add_argument("--plain-prompts", type=int, default=200)
    parser.add_argument("--thinking-prompts", type=int, default=30)
    parser.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    parser.add_argument("--reference", type=Path, help="earlier output with the hf replies (when hf is not run here)")
    parser.add_argument("--output", type=Path, default=Path("runs/throughput") / f"{datetime.now(UTC):%Y%m%dT%H%M%S}.jsonl")
    return parser.parse_args()


def measure(
    llm: HuggingFaceLLM,
    common: dict[str, Any],
    prompts: Sequence[SlicePrompt],
    args: argparse.Namespace,
    reference: Sequence[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The result of one backend at one batch size (`llm.batch_size`), and its reply records (plain, then thinking)."""
    llm.thinking = False
    token_lists = [tokenize_text(llm._tokenizer, llm.render(item.prompt))[0].tolist() for item in prompts[:32]]
    rows = fixed_length_rows(token_lists, args.prompt_tokens, llm.batch_size)
    result = common | throughput(llm, rows, args.completion_tokens)
    thinking_prompts = prompts[: args.thinking_prompts]
    records = reply_records(common, prompts, replies(llm, prompts, False), False)
    records += reply_records(common, thinking_prompts, replies(llm, thinking_prompts, True), True)
    if reference is not None:
        result |= equivalence(reference, records, llm)
    hits = [record["hits_at_1"] for record in records if not record["thinking"]]
    return result | {"hits_at_1": sum(hits) / len(hits), "thinking_tokens_per_second": effective_speed(records)}, records


def main() -> int:
    """Measure every model x backend x batch size, write the JSONL and print the table."""
    args = parse_arguments()
    prompts = slice_prompts(args.slices_dir, args.plain_prompts)
    capture = LogCapture()
    logging.getLogger("transformers").addHandler(capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with args.output.open("a", encoding="utf-8") as output:

        def write(*records: dict[str, Any]) -> None:
            """Append records to the output, flushed so an interrupted run keeps them."""
            output.writelines(json.dumps(record) + "\n" for record in records)
            output.flush()

        write(environment(args))
        for model in args.models:
            reference = read_reference(args.reference, model, prompts, args.thinking_prompts) if args.reference else None
            backends: list[Backend] = [name for name in BACKENDS if name in args.backends]  # hf first: the reference
            for backend in backends:
                seen = len(capture.messages)
                try:
                    llm = load(backend, model)
                except Exception as error:
                    results.append({"model": model, "backend": backend, "error": repr(error)})
                    write({"kind": "result", **results[-1]})
                    continue
                with llm:
                    for batch_size in [1] if backend == "hf" else args.batch_sizes:
                        common = {"model": model, "backend": backend, "batch_size": batch_size}
                        llm.batch_size = batch_size
                        try:
                            result, records = measure(llm, common, prompts, args, reference)
                        except Exception as error:
                            logging.getLogger(__name__).exception("%s %s batch %d failed", model, backend, batch_size)
                            result, records = common | {"error": repr(error)}, []
                        if backend == "hf" and args.reference is None:
                            reference = records
                        result["slow_path"] = any(SLOW_PATH.search(message) for message in capture.messages[seen:])
                        results.append(result)
                        write(*records, {"kind": "result", **result})
    slow = sorted({message for message in capture.messages if SLOW_PATH.search(message)})
    print(table(results))
    print("\ntransformers slow-path warnings (logged once per process):", *(slow or ["none"]), sep="\n- ")
    print(f"\nwritten to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
