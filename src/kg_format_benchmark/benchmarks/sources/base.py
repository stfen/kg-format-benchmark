"""Base class and names of the supported KG benchmarks."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

from kg_format_benchmark.models.questions import Question, QuestionKind


class BenchmarkName(StrEnum):
    """Stable identifiers of the benchmarks, used in the CLI and as slice file names."""

    BIOSTRAT_QA = "BioStrat-QA"
    HIDDEN_PATH_QA = "HiddenPathQA"
    LATAMQA_CINE = "LatamQA-Cine"
    CHRONOQG = "ChronoQG"


class Benchmark(ABC):
    """An external KG benchmark: where its raw files come from and how to cut a slice from them.

    A slice is a fixed, seeded sample of questions with one subgraph each; it is what the
    experiments read, so every format sees exactly the same questions and triples.
    `released` is the first public release of the questions (preprint date); runs only pair a
    benchmark with models released before it, so the questions cannot be in their training data.
    """

    name: ClassVar[BenchmarkName]
    files: ClassVar[Mapping[str, str]]  # path under the raw data directory -> download URL
    released: ClassVar[date]
    question_kind: ClassVar[QuestionKind]

    @abstractmethod
    def build_slice(self, raw_dir: Path, num_questions: int, seed: int) -> Sequence[Question]:
        """Read the downloaded files from `raw_dir` and return a slice of up to `num_questions` questions."""
        raise NotImplementedError
