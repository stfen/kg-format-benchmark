"""Facts needed to reproduce a run: code version, packages, hardware, exact inputs and settings.

A run folder has one run-level manifest (`manifest.json`, written when the folder is created) and one manifest
per session (`sessions/<station>-<session>.json`), which only that session writes: its station, hardware,
versions, start and stop, why it stopped, how many units it did and which models it loaded.
`combined_manifest` puts them together for readers.
"""

import hashlib
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from kg_format_benchmark.aliases import alias_path
from kg_format_benchmark.benchmarks import BenchmarkName
from kg_format_benchmark.llm import LLM
from kg_format_benchmark.llm.device import effective_dtype
from kg_format_benchmark.llm.huggingface import CHAT_TEMPLATE_DATE
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.verbalization import verbalization_path
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.naming import config_hash

PACKAGES = ("kg-format-benchmark", "torch", "transformers", "pydantic", "pandas")
THINKING_POLICY = (
    "budget forcing: thinking capped at thinking_max_new_tokens, or cut after the first copy of a loop (loop_guard), then closed"
)

type Manifest = dict[str, Any]


def run_manifest(run: str, config: RunConfig, questions: Mapping[BenchmarkName, Sequence[Question]]) -> Manifest:
    """The run-level manifest, written once when the run folder is created: what every session of the run uses."""
    return {
        "run": run,
        "config_hash": config_hash(config),
        "started_at": now(),
        "generation": generation_settings(config),
        "triple_order": str(config.triple_order),
        "subgraph": config.subgraph.model_dump(mode="json"),
        "slices": slice_checksums(config, questions),
    }


def slice_checksums(config: RunConfig, questions: Mapping[BenchmarkName, Sequence[Question]]) -> dict[str, Any]:
    """Per benchmark, the slice file (with checksum), questions, alias file and templates the run uses."""
    return {name: slice_inputs(config, name, selected) for name, selected in questions.items()}


def session_entry(station: str, session: str, options: Mapping[str, Any]) -> Manifest:
    """The manifest of a session that is starting on `station`, with the command-line `options` that shape it."""
    return {
        "station": station,
        "session": session,
        "pid": os.getpid(),
        "status": "running",
        "reason": None,
        "started_at": now(),
        "stopped_at": None,
        "units_done": 0,
        "units_reused": 0,
        "run_complete": False,
        "options": dict(options),
        "environment": environment(),
        "hardware": hardware(),
        "models": {},
        "canary": {},
        "error": None,
    }


def end_session(entry: Manifest, status: str, reason: str, error: BaseException | None = None) -> Manifest:
    """The session's manifest with its final status ('finished', 'paused', 'failed' or 'interrupted'), reason and end."""
    return entry | {"status": status, "reason": reason, "stopped_at": now(), "error": None if error is None else repr(error)}


def combined_manifest(run: Manifest, sessions: Sequence[Manifest]) -> Manifest:
    """The run-level manifest with its sessions (oldest first), as readers see it.

    `status` is the latest session's, or 'finished' once a session found every unit of the run done;
    `finished_at` and `environment` come from the latest session, `models` from all of them. A run folder from
    before sessions has none and is returned as saved.
    """
    if not sessions:
        return run
    latest = sessions[-1]
    models = dict(run.get("models", {}))
    for session in sessions:
        models |= session.get("models", {})
    complete = any(session.get("run_complete") for session in sessions)
    return run | {
        "status": "finished" if complete else latest.get("status"),
        "finished_at": latest.get("stopped_at"),
        "environment": latest.get("environment"),
        "models": models,
        "sessions": list(sessions),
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
    """Which slice file (with checksum), questions, alias file and relation templates a benchmark used."""
    path = config.slices_dir / f"{name}.jsonl"
    return {
        "file": str(path),
        "sha256": file_sha256(path),
        "questions": [question.id for question in questions],
        "aliases": optional_file(alias_path(config.aliases_dir, name)),  # None: alias scores equal strict scores
        "templates": optional_file(verbalization_path(config.verbalization_dir, name))
        if Condition.NATURAL_LANGUAGE in config.conditions
        else None,
    }


def optional_file(path: Path) -> dict[str, str] | None:
    """Path and checksum of an input file, or None if it does not exist."""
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


def now() -> str:
    """The current time in UTC, ISO 8601."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def hardware() -> dict[str, Any]:
    """This station's GPU (name, memory in GiB), NVIDIA driver and the CUDA version torch was built for."""
    if not torch.cuda.is_available():
        return {"gpu": None, "vram_gb": None, "driver": None, "cuda": torch.version.cuda}
    return {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
        "driver": _nvidia_driver(),
        "cuda": torch.version.cuda,
    }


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


def _nvidia_driver() -> str | None:
    """The NVIDIA driver version from `nvidia-smi`, or None if it cannot be asked."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.splitlines()[0].strip() if output.strip() else None


def _version(package: str) -> str | None:
    """Installed version of a package, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
