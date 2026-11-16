"""Supported KG benchmarks and how to cut fixed, seeded question slices from them.

To add a benchmark: add a `BenchmarkName` member, subclass `Benchmark` in its own module and
register an instance in `BENCHMARKS`.
"""

from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName
from kg_format_benchmark.benchmarks.sources.biostrat import BioStratQA
from kg_format_benchmark.benchmarks.sources.chronoqg import ChronoQG
from kg_format_benchmark.benchmarks.sources.hiddenpathqa import HiddenPathQA
from kg_format_benchmark.benchmarks.sources.latamqa import LatamQACine

BENCHMARKS: dict[BenchmarkName, Benchmark] = {
    BenchmarkName.BIOSTRAT_QA: BioStratQA(),
    BenchmarkName.HIDDEN_PATH_QA: HiddenPathQA(),
    BenchmarkName.LATAMQA_CINE: LatamQACine(),
    BenchmarkName.CHRONOQG: ChronoQG(),
}

__all__ = ["BENCHMARKS", "Benchmark", "BenchmarkName", "BioStratQA", "ChronoQG", "HiddenPathQA", "LatamQACine"]
