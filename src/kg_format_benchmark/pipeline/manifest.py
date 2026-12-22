"""Facts needed to reproduce a run: code version, packages, hardware, exact inputs and settings.

The run manifest (`manifest.json`) is built here from plain values; the runner writes it at the
start, after each model has loaded and when the run ends.
"""

import hashlib
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from kg_format_benchmark.aliases import alias_path
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.llm import LLM
from kg_format_benchmark.llm.device import effective_dtype
from kg_format_benchmark.llm.huggingface import CHAT_TEMPLATE_DATE
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.naming import config_hash

PACKAGES = ("kg-format-benchmark", "torch", "transformers", "pydantic", "pandas")
THINKING_POLICY = (
    "budget forcing: thinking capped at thinking_max_new_tokens, or cut after the first copy of a loop (loop_guard), then closed"
)

type Manifest = dict[str, Any]


def start_manifest(
    run: str, config: RunConfig, questions: Mapping[BenchmarkName, Sequence[Question]], previous: Manifest
) -> Manifest:
    """The manifest at the start of a run, or of a resume when `previous` is the saved one.

    A resume keeps the first start time and the models loaded so far, and adds its own time to `resumed_at`.
    """
    return {
        "run": run,
        "status": "running",
        "config_hash": config_hash(config),
        "started_at": previous.get("started_at", now()),
        "resumed_at": [*previous.get("resumed_at", []), now()] if previous else [],
        "finished_at": None,
        "environment": environment(),
        "generation": generation_settings(config),
        "triple_order": str(config.triple_order),
        "subgraph": config.subgraph.model_dump(mode="json"),
        "slices": {name: slice_inputs(config, name, selected) for name, selected in questions.items()},
        "models": previous.get("models", {}),
    }


def generation_settings(config: RunConfig) -> dict[str, Any]:
    """The shared decoding settings, plus what is fixed in code: greedy decoding, thinking policy, template date."""
    return {
        **config.generation.model_dump(),
        "decoding": "greedy",
        "thinking": THINKING_POLICY,
        "chat_template_date": CHAT_TEMPLATE_DATE,
    }


def slice_inputs(config: RunConfig, name: BenchmarkName, questions: Sequence[Question]) -> dict[str, Any]:
    """Which slice file (with checksum), questions and alias file a benchmark used."""
    path = config.slices_dir / f"{name}.jsonl"
    return {
        "file": str(path),
        "sha256": file_sha256(path),
        "questions": [question.id for question in questions],
        "aliases": alias_file(alias_path(config.aliases_dir, name)),
    }


def alias_file(path: Path) -> dict[str, str] | None:
    """Which alias file a benchmark used (None if it has none, so alias scores equal strict scores)."""
    return {"file": str(path), "sha256": file_sha256(path)} if path.exists() else None


def model_entry(config: RunConfig, model: ModelSpec, llm: LLM, load_seconds: float) -> dict[str, Any]:
    """What was loaded for one model: Hub revision, device, precision, offload, token budgets, release date and load time."""
    return {
        "name": model.name,
        "thinking": model.thinking,
        "max_new_tokens": llm.max_new_tokens,
        "thinking_budget": config.thinking_budget_for(model),
        "revision": llm.revision,
        "device": llm.device,
        "dtype": str(effective_dtype(config.generation.dtype, llm.device)).removeprefix("torch."),
        "offload": model.offload,
        "load_seconds": round(load_seconds, 1),
        "released": str(model.release_date),
    }


def end_manifest(manifest: Manifest, status: str, error: BaseException | None = None) -> Manifest:
    """The manifest with the run's final status ('finished', 'failed' or 'interrupted'), end time and error."""
    return manifest | {"status": status, "finished_at": now(), "error": None if error is None else repr(error)}


def now() -> str:
    """The current time in UTC, ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def environment() -> dict[str, Any]:
    """Python, OS, machine and the versions of the packages that affect results."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {package: _version(package) for package in PACKAGES},
        "git": git_state(),
        "command": sys.argv,
    }


def git_state() -> dict[str, Any] | None:
    """Current commit and whether there are uncommitted changes, or None outside a git repository."""
    try:
        commit = _git("rev-parse", "HEAD")
        changes = _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(changes), "changed_files": changes.splitlines()}


def file_sha256(path: Path) -> str:
    """Checksum of a file, to prove later which exact slice a run used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*arguments: str) -> str:
    """Run a git command and return its trimmed output."""
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def _version(package: str) -> str | None:
    """Installed version of a package, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
