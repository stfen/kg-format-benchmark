"""A run folder: config, manifests, prompts, predictions, summaries and logs of one run, shared by every station.

Every session writes only its own files (`predictions/`, `sessions/` and `logs/` `<station>-<session>.*`) and appends
each prediction with `flush` + `fsync`. Shared files are written once (`write_exclusive`) or replaced as a whole
(`write_atomic`), so stations on a shared file system never write into the same file at the same time.
"""

import json
import logging
import os
import socket
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from kg_format_benchmark.models.variants import LEGACY_VARIANT_ID
from kg_format_benchmark.pipeline.config import RunConfig, dump_config, load_saved_config
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME
from kg_format_benchmark.pipeline.manifest import combined_manifest
from kg_format_benchmark.pipeline.naming import config_hash
from kg_format_benchmark.pipeline.records import PredictionKey, PredictionRecord, PromptRecord

logger = logging.getLogger(f"{LOGGER_NAME}.run_dir")


class ConfigMismatchError(ValueError):
    """A run folder that already holds a different config than the one it is asked to run."""


class RunDirectory:
    """Reads and writes the files of one run folder; see the module docstring for who writes what."""

    CONFIG = "config.yaml"
    MANIFEST = "manifest.json"
    PROMPTS = "prompts.jsonl"
    PREDICTIONS = "predictions.jsonl"  # runs from before sessions; still read
    PREDICTIONS_DIR = "predictions"
    SESSIONS_DIR = "sessions"
    LOCKS_DIR = "locks"
    CANARY_DIR = "canary"
    LOGS_DIR = "logs"
    SUMMARY_CSV = "summary.csv"
    SUMMARY_MARKDOWN = "summary.md"

    def __init__(self, path: Path):
        """Use an existing run folder (e.g. to resume or summarize it)."""
        self.path = path

    @classmethod
    def create(cls, base_dir: Path, name: str) -> "RunDirectory":
        """Create a new, empty run folder `base_dir/name`, adding `_2`, `_3`, ... if the name is taken."""
        path = base_dir / name
        attempt = 2
        while path.exists():
            path = base_dir / f"{name}_{attempt}"
            attempt += 1
        path.mkdir(parents=True)
        return cls(path)

    @classmethod
    def open(cls, path: Path, config: RunConfig) -> tuple["RunDirectory", bool]:
        """The run folder `path` for `config`, and whether this call created it.

        A folder without a config gets this one; a folder with another config (other `config_hash`) raises
        `ConfigMismatchError`, so a resume never mixes two experiments.
        """
        run_dir = cls(path)
        created = run_dir.write_config(config)
        if not created and config_hash(saved := run_dir.read_config()) != config_hash(config):
            raise ConfigMismatchError(
                f"{path} holds config {config_hash(saved)}, not {config_hash(config)}: use another --run-dir"
            )
        return run_dir, created

    @property
    def name(self) -> str:
        """The run's name, which is its folder name."""
        return self.path.name

    def file(self, name: str) -> Path:
        """Path of one of the run's files or folders, e.g. `run_dir.file(RunDirectory.MANIFEST)`."""
        return self.path / name

    def write_config(self, config: RunConfig) -> bool:
        """Save the exact config of the run unless the folder has one already; True if this call saved it."""
        return write_exclusive(self.file(self.CONFIG), dump_config(config))

    def read_config(self) -> RunConfig:
        """Load the run's saved config."""
        return load_saved_config(self.file(self.CONFIG))

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """Save the run-level manifest (replaces the previous version at once)."""
        write_atomic(self.file(self.MANIFEST), _json(manifest))

    def read_run_manifest(self) -> dict[str, Any]:
        """The run-level manifest as saved, or an empty dict if none was written yet."""
        return _read_json(self.file(self.MANIFEST))

    def read_manifest(self) -> dict[str, Any]:
        """The run-level manifest combined with every session's (`manifest.combined_manifest`)."""
        return combined_manifest(self.read_run_manifest(), self.read_sessions())

    def write_session(self, session: str, entry: dict[str, Any]) -> None:
        """Save one session's manifest file (replaces its previous version at once)."""
        write_atomic(self.file(self.SESSIONS_DIR) / f"{session}.json", _json(entry))

    def read_sessions(self) -> list[dict[str, Any]]:
        """Every session's manifest, oldest first."""
        sessions = [_read_json(path) for path in sorted(self.file(self.SESSIONS_DIR).glob("*.json"))]
        return sorted(sessions, key=lambda entry: entry.get("started_at", ""))

    def write_prompts(self, prompts: Iterable[PromptRecord]) -> None:
        """Save every prompt of the run (replaced at once; prompts do not depend on the model or the station)."""
        write_atomic(
            self.file(self.PROMPTS), "".join(json.dumps(prompt.to_dict(), ensure_ascii=False) + "\n" for prompt in prompts)
        )

    def session_log(self, session: str) -> Path:
        """The log file of one session (its folder created)."""
        path = self.file(self.LOGS_DIR) / f"{session}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def prediction_writer(self, session: str) -> "PredictionWriter":
        """The durable writer of one session's predictions file."""
        return PredictionWriter(self.file(self.PREDICTIONS_DIR) / f"{session}.jsonl")

    def prediction_files(self) -> list[Path]:
        """Every predictions file: the single file of an older run, then one per session."""
        legacy = self.file(self.PREDICTIONS)
        return [legacy] * legacy.exists() + sorted(self.file(self.PREDICTIONS_DIR).glob("*.jsonl"))

    def read_predictions(self) -> list[dict[str, Any]]:
        """Every prediction row of every file: the older single file first, then the sessions in the order they started.

        Rows keep the order they were written in within a session; a unit retried or generated on two stations
        appears more than once (`merge.union_rows` keeps one per key).
        """
        files = [read_rows(path) for path in self.prediction_files()]
        files.sort(key=lambda rows: (rows[0].get("session") or "") if rows else "")
        return [row for rows in files for row in rows]

    def completed_keys(self) -> set[PredictionKey]:
        """Keys of generations that finished without an error, in any file; failed ones are retried on resume."""
        return {row_key(row) for row in self.read_predictions() if row["error"] is None}


class PredictionWriter:
    """Appends one session's records to its own file; a record is on disk (flushed and fsynced) when `write` returns."""

    def __init__(self, path: Path):
        """Write to `path`, which is created with the first record."""
        self.path = path
        self._file = None

    def write(self, record: PredictionRecord) -> None:
        """Append one record as a JSON line and force it to disk."""
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - kept open for the whole session
        self._file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._file.flush()
        os.fsync(self._file.fileno())

    def close(self) -> None:
        """Close the file, if a record was written."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> Self:
        """Return the writer for use in a `with` block."""
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the file when the `with` block ends, also on errors."""
        self.close()


def row_key(row: Mapping[str, Any]) -> PredictionKey:
    """The work-unit key of a raw prediction row; rows from before subgraph variants get `LEGACY_VARIANT_ID`."""
    return (row["benchmark"], row["question_id"], row.get("variant", LEGACY_VARIANT_ID), row["model"], row["condition"])


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The JSON rows of a JSONL file.

    A last line without its newline that is not valid JSON was cut off mid-write (a crash, or a row another
    station is writing right now): it is dropped and logged. A broken line anywhere else raises `ValueError`.
    """
    *complete, last = path.read_bytes().split(b"\n")
    rows = [_parse_line(line, path, number) for number, line in enumerate(complete, start=1) if line.strip()]
    if last.strip():
        try:
            rows.append(json.loads(last.decode("utf-8", errors="replace")))
        except json.JSONDecodeError:
            logger.warning("%s: dropped a truncated last line (%d bytes)", path, len(last))
    return rows


def write_atomic(path: Path, text: str) -> None:
    """Replace `path` with `text` at once: readers see the old or the new file, never a half-written one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    _write_synced(temporary, text)
    os.replace(temporary, path)


def write_exclusive(path: Path, text: str) -> bool:
    """Create `path` with `text` unless it exists, at once (two writers: exactly one wins); True if this call did."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    _write_synced(temporary, text)
    try:
        os.link(temporary, path)
    except FileExistsError:
        return False
    finally:
        temporary.unlink()
    return True


def _temporary(path: Path) -> Path:
    """A temporary name next to `path` that no other station, process or thread uses."""
    return path.with_name(f".{path.name}.{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}.tmp")


def _write_synced(path: Path, text: str) -> None:
    """Write a file and force it to disk."""
    with open(path, "w", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())


def _parse_line(line: bytes, path: Path, number: int) -> dict[str, Any]:
    """One complete JSONL line; raises `ValueError` naming the file and line if it is broken."""
    try:
        return json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{path}:{number}: broken line in the middle of the file: {error}") from error


def _json(data: dict[str, Any]) -> str:
    """Indented JSON text with a final newline."""
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON file's content, or an empty dict if it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
