"""Build the question slices of several benchmarks: download raw files, cut slices, write them to disk."""

import statistics
from collections.abc import Sequence
from pathlib import Path

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.download import download
from kg_format_benchmark.benchmarks.jsonl import read_slice, write_slice
from kg_format_benchmark.models.questions import Question

TRAINING_SEED_OFFSET = 1_000  # training slices are sampled with a different seed than evaluation slices
TRAINING_DIR = "train"


def slice_path(data_dir: Path, name: BenchmarkName) -> Path:
    """Evaluation slice of a benchmark: `<data_dir>/slices/<name>.jsonl`."""
    return data_dir / "slices" / f"{name}.jsonl"


def training_slice_path(slices_dir: Path, name: BenchmarkName) -> Path:
    """Training slice of a benchmark (for the KG embedding encoder): `<slices_dir>/train/<name>.jsonl`."""
    return slices_dir / TRAINING_DIR / f"{name}.jsonl"


def build_slices(names: Sequence[BenchmarkName], num_questions: int, seed: int, data_dir: Path) -> None:
    """Download the raw files of each benchmark, build its slice and write `<data_dir>/slices/<name>.jsonl`."""
    raw_dir = data_dir / "raw"
    for name in names:
        benchmark = BENCHMARKS[name]
        download(benchmark.files, raw_dir)
        questions = benchmark.build_slice(raw_dir, num_questions, seed)
        write_slice(slice_path(data_dir, name), questions)
        _report(name, questions)


def build_training_slices(names: Sequence[BenchmarkName], num_questions: int, seed: int, data_dir: Path) -> None:
    """Build training slices that share no question with the evaluation slices.

    A slice of `num_questions` + (evaluation size) questions is cut with another seed, evaluation
    questions are removed and the first `num_questions` kept. Benchmarks with few eligible questions
    can give fewer. The evaluation slices must exist (`kgfb slices` first).
    """
    raw_dir = data_dir / "raw"
    for name in names:
        evaluation_ids = {question.id for question in read_slice(slice_path(data_dir, name))}
        benchmark = BENCHMARKS[name]
        download(benchmark.files, raw_dir)
        candidates = benchmark.build_slice(raw_dir, num_questions + len(evaluation_ids), seed + TRAINING_SEED_OFFSET)
        questions = [question for question in candidates if question.id not in evaluation_ids][:num_questions]
        write_slice(training_slice_path(data_dir / "slices", name), questions)
        _report(f"{name} (train)", questions)


def _report(label: str, questions: Sequence[Question]) -> None:
    """Print how many questions a slice has and how large their subgraphs are."""
    if not questions:
        print(f"{label}: no questions")
        return
    sizes = [len(question.subgraph) for question in questions]
    print(
        f"{label}: {len(questions)} questions, triples/question median {statistics.median_low(sizes)} "
        f"(min {min(sizes)}, max {max(sizes)})"
    )
