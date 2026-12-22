"""Build the question slices of several benchmarks: download raw files, cut slices, write them to disk."""

import statistics
from collections.abc import Sequence
from pathlib import Path

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.download import download
from kg_format_benchmark.benchmarks.jsonl import write_slice
from kg_format_benchmark.models.questions import Question


def slice_path(data_dir: Path, name: BenchmarkName) -> Path:
    """Evaluation slice of a benchmark: `<data_dir>/slices/<name>.jsonl`."""
    return data_dir / "slices" / f"{name}.jsonl"


def build_slices(names: Sequence[BenchmarkName], num_questions: int, seed: int, data_dir: Path) -> None:
    """Download the raw files of each benchmark, build its slice and write `<data_dir>/slices/<name>.jsonl`."""
    raw_dir = data_dir / "raw"
    for name in names:
        benchmark = BENCHMARKS[name]
        download(benchmark.files, raw_dir)
        questions = benchmark.build_slice(raw_dir, num_questions, seed)
        write_slice(slice_path(data_dir, name), questions)
        _report(name, questions)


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
