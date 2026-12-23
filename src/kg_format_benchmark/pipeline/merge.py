"""Union of prediction rows by work-unit key, the duplicates whose replies differ, and merging copied run folders.

Several sessions (on one station or on several) can write rows of the same run folder, each into its own file.
Readers take one row per work-unit key; a unit generated twice with different replies is a conflict to report.
"""

import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kg_format_benchmark.pipeline.naming import config_hash
from kg_format_benchmark.pipeline.records import PredictionKey
from kg_format_benchmark.pipeline.run_dir import RunDirectory, row_key


class MergeError(ValueError):
    """Run folders that cannot be merged: different configs or different slices."""


@dataclass(frozen=True)
class Conflict:
    """A work unit generated more than once with different replies, e.g. on two stations."""

    key: PredictionKey
    replies: tuple[tuple[str, str | None], ...]  # (station/session, reply) of every successful row of the unit


@dataclass(frozen=True)
class PredictionUnion:
    """One row per work-unit key, with how many extra successful rows there were and which of them disagree."""

    rows: list[dict[str, Any]]
    duplicates: int
    conflicts: list[Conflict]


def union_rows(rows: Iterable[dict[str, Any]]) -> PredictionUnion:
    """The first successful row of every key, else its last failed one, in the order the chosen rows were written."""
    chosen: dict[PredictionKey, tuple[int, dict[str, Any]]] = {}
    successful: dict[PredictionKey, list[dict[str, Any]]] = {}
    for position, row in enumerate(rows):
        key = row_key(row)
        if row["error"] is None:
            successful.setdefault(key, []).append(row)
        previous = chosen.get(key)
        if previous is None or previous[1]["error"] is not None:
            chosen[key] = (position, row)
    conflicts = [
        Conflict(key, tuple((_writer(row), row.get("reply")) for row in key_rows))
        for key, key_rows in successful.items()
        if len({row.get("reply") for row in key_rows}) > 1
    ]
    duplicates = sum(len(key_rows) - 1 for key_rows in successful.values())
    ordered = [row for _, row in sorted(chosen.values(), key=lambda entry: entry[0])]
    return PredictionUnion(ordered, duplicates, conflicts)


def conflict_lines(union: PredictionUnion) -> list[str]:
    """A short report of the duplicates: how many, and every unit whose replies differ."""
    if not union.duplicates:
        return []
    lines = [f"{union.duplicates} duplicate generations, {len(union.conflicts)} with different replies"]
    for conflict in union.conflicts:
        lines.append("  " + " / ".join(conflict.key))
        lines += [f"    {writer}: {reply!r}" for writer, reply in conflict.replies]
    return lines


def merge_runs(out: Path, sources: Sequence[Path]) -> PredictionUnion:
    """Copy the session files of run folders made elsewhere into `out` and return the union of their predictions.

    Every source (and `out`, if it exists) must have the same `config_hash`, slice checksums and alias files. A
    source's single `predictions.jsonl` (an older run) becomes `predictions/<source name>.jsonl`.
    """
    runs = [RunDirectory(path) for path in sources]
    target = RunDirectory(out)
    _check_same_inputs([*runs, target] if target.file(RunDirectory.CONFIG).exists() else runs)
    if not target.file(RunDirectory.CONFIG).exists():
        target.path.mkdir(parents=True, exist_ok=True)
        for name in (RunDirectory.CONFIG, RunDirectory.MANIFEST, RunDirectory.PROMPTS):
            if runs[0].file(name).exists():
                shutil.copy2(runs[0].file(name), target.file(name))
    for source in runs:
        _copy_session_files(source, target)
    return union_rows(target.read_predictions())


def _check_same_inputs(runs: Sequence[RunDirectory]) -> None:
    """Raise `MergeError` unless every run has the same config hash and the same slice, alias and template files."""
    hashes = {run.path: config_hash(run.read_config()) for run in runs}
    if len(set(hashes.values())) > 1:
        raise MergeError("different configs: " + ", ".join(f"{path} ({digest})" for path, digest in hashes.items()))
    slices = {run.path: _slice_checksums(run) for run in runs}
    if len({tuple(sorted(checksums.items())) for checksums in slices.values()}) > 1:
        listing = ", ".join(f"{path} {checksums}" for path, checksums in slices.items())
        raise MergeError(f"different slice, alias or template files: {listing}")


def _slice_checksums(run: RunDirectory) -> dict[str, tuple[str | None, ...]]:
    """Benchmark -> sha256 of the slice, alias and template file (None: not used) of the run, from its manifest."""
    slices = run.read_run_manifest().get("slices", {})
    return {
        name: (entry["sha256"], *((entry.get(file) or {}).get("sha256") for file in ("aliases", "templates")))
        for name, entry in slices.items()
    }


def _copy_session_files(source: RunDirectory, target: RunDirectory) -> None:
    """Copy the predictions, session manifests, canaries and logs of one run folder that `target` does not have yet.

    A model's canary is kept from the first folder that has one (the others are compared with it on the next session).
    """
    legacy = source.file(RunDirectory.PREDICTIONS)
    if legacy.exists():
        _copy_new(legacy, target.file(RunDirectory.PREDICTIONS_DIR) / f"{source.name}.jsonl")
    for folder in (RunDirectory.PREDICTIONS_DIR, RunDirectory.SESSIONS_DIR, RunDirectory.CANARY_DIR, RunDirectory.LOGS_DIR):
        for path in sorted(source.file(folder).glob("*")):
            destination = target.file(folder) / path.name
            if folder != RunDirectory.CANARY_DIR or not destination.exists():
                _copy_new(path, destination)


def _copy_new(path: Path, destination: Path) -> None:
    """Copy a file unless `destination` exists; an existing destination with other content is an error."""
    if destination.exists():
        if destination.read_bytes() != path.read_bytes():
            raise MergeError(f"{destination} exists with other content than {path}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)


def _writer(row: dict[str, Any]) -> str:
    """Which station and session wrote a row ('?' for rows from before sessions)."""
    return f"{row.get('station') or '?'}/{row.get('session') or '?'}"
