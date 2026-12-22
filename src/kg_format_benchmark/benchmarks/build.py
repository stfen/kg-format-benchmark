"""Build the question slices of several benchmarks: download raw files, cut slices, write them to disk."""

import statistics
from collections.abc import Sequence
from pathlib import Path

from kg_format_benchmark.benchmarks import BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.download import download
from kg_format_benchmark.benchmarks.jsonl import read_jsonl, write_slice
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.variants import distractor_count

REPORTED_NOISE = ("fill_to_40", "r8")  # noise levels whose shortfall (pool too small) the build reports


def slice_path(data_dir: Path, name: BenchmarkName) -> Path:
    """Evaluation slice of a benchmark: `<data_dir>/slices/<name>.jsonl`."""
    return data_dir / "slices" / f"{name}.jsonl"


def slice_question_ids(path: Path) -> list[str]:
    """The question ids of an existing slice file, in its order (any slice schema)."""
    return [row["id"] for row in read_jsonl(path)]


def build_slices(
    names: Sequence[BenchmarkName], num_questions: int, question_seed: int, data_dir: Path, keep_question_ids: bool = False
) -> None:
    """Download the raw files of each benchmark, build its slice and write `<data_dir>/slices/<name>.jsonl`.

    With `keep_question_ids`, each slice is rebuilt for the questions of its existing slice file, in the
    same order, instead of sampling `num_questions` new ones.
    """
    raw_dir = data_dir / "raw"
    for name in names:
        benchmark = BENCHMARKS[name]
        download(benchmark.files, raw_dir)
        path = slice_path(data_dir, name)
        question_ids = slice_question_ids(path) if keep_question_ids else None
        questions = benchmark.build_slice(raw_dir, num_questions, question_seed, question_ids)
        write_slice(path, questions)
        print(slice_report(name, questions))


def slice_report(label: str, questions: Sequence[Question]) -> str:
    """How many questions a slice has, how large their evidence and distractor pools are, and which noise levels fall short."""
    if not questions:
        return f"{label}: no questions"
    lines = [
        f"{label}: {len(questions)} questions",
        f"  evidence triples/question: {_spread([len(question.evidence) for question in questions])}",
        f"  distractor pool/question: {_spread([len(question.distractor_pool) for question in questions])}",
    ]
    for noise in REPORTED_NOISE:
        short = sum(len(question.distractor_pool) < distractor_count(noise, len(question.evidence)) for question in questions)
        lines.append(f"  pool too small for {noise}: {short} questions")
    return "\n".join(lines)


def _spread(sizes: Sequence[int]) -> str:
    """Median, minimum and maximum of some sizes."""
    return f"median {statistics.median_low(sizes)} (min {min(sizes)}, max {max(sizes)})"
