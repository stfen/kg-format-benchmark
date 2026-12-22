"""A session's claim on one model of a run folder (D12): `locks/<model>.lock`, created atomically, kept alive by a heartbeat.

The lock file holds the station, pid, session and the time of its last heartbeat, refreshed every minute by a
background thread. A lock whose heartbeat is older than 10 minutes belongs to a session that died: it is stale and
the next station takes it over.
"""

import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME
from kg_format_benchmark.pipeline.naming import slugify
from kg_format_benchmark.pipeline.run_dir import write_atomic
from kg_format_benchmark.pipeline.schedule import Shard

logger = logging.getLogger(f"{LOGGER_NAME}.locks")
HEARTBEAT_SECONDS = 60.0
STALE_SECONDS = 600.0


def lock_file_name(model_key: str, shard: Shard | None = None) -> str:
    """The lock file of a model (and shard, when sessions split a model's questions), safe for file names."""
    part = f".shard{shard.index}of{shard.count}" if shard is not None else ""
    return f"{slugify(model_key)}{part}.lock"


class ModelLock:
    """The lock file `path` as claimed by one session; `acquire` it, then `release` it when the model is done."""

    def __init__(
        self,
        path: Path,
        station: str,
        session: str,
        clock: Callable[[], float] = time.time,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        stale_seconds: float = STALE_SECONDS,
    ):
        """A lock at `path` for `station`'s `session`; `clock` gives seconds since the epoch (tests pass a fake one)."""
        self.path = path
        self.owner = {"station": station, "pid": os.getpid(), "session": session}
        self.clock = clock
        self.heartbeat_seconds = heartbeat_seconds
        self.stale_seconds = stale_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.lost = False  # another station took the lock over (this session's heartbeat had stopped too long)

    def acquire(self) -> dict[str, Any] | None:
        """Claim the lock and start the heartbeat; None on success, else the content of the live lock held by another.

        A stale lock is taken over: it is renamed away (only one station can do that) and created anew.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                holder = read_lock(self.path)
                if holder is None:
                    continue
                age = self.clock() - holder["heartbeat"]
                if age < self.stale_seconds:
                    return holder
                logger.warning("%s: taking over a stale lock (heartbeat %.0f s ago): %s", self.path.name, age, holder)
                self._break(holder)
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                output.write(self._content())
                output.flush()
                os.fsync(output.fileno())
            self._start_heartbeat()
            return None
        return read_lock(self.path) or {}

    def release(self) -> None:
        """Stop the heartbeat and remove the lock file if it is still this session's."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self.holds():
            self.path.unlink(missing_ok=True)

    def holds(self) -> bool:
        """Whether the lock file is this session's."""
        holder = read_lock(self.path)
        return holder is not None and all(holder.get(key) == value for key, value in self.owner.items())

    def beat(self) -> None:
        """Refresh the heartbeat, or mark the lock `lost` if another session holds it now."""
        if not self.holds():
            self.lost = True
            self._stop.set()
            logger.error("%s: lost the lock to %s", self.path.name, read_lock(self.path))
            return
        write_atomic(self.path, self._content())

    def _start_heartbeat(self) -> None:
        """Refresh the heartbeat every `heartbeat_seconds` in a background thread until `release`."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._heartbeat_loop, name=f"heartbeat {self.path.name}", daemon=True)
        self._thread.start()

    def _heartbeat_loop(self) -> None:
        """Beat until stopped."""
        while not self._stop.wait(self.heartbeat_seconds):
            self.beat()

    def _content(self) -> str:
        """The lock file's text: owner and the current heartbeat."""
        return json.dumps(self.owner | {"heartbeat": self.clock()}) + "\n"

    def _break(self, holder: dict[str, Any]) -> None:
        """Remove the stale lock `holder`, unless another station replaced it in the meantime."""
        grave = self.path.with_name(f"{self.path.name}.stale-{self.owner['station']}-{self.owner['pid']}")
        try:
            os.rename(self.path, grave)
        except FileNotFoundError:
            return
        if read_lock(grave) != holder:  # a fresh lock was renamed away: give it back
            with contextlib.suppress(FileExistsError):
                os.link(grave, self.path)
        grave.unlink(missing_ok=True)


def read_lock(path: Path) -> dict[str, Any] | None:
    """A lock file's content, or None if there is none.

    A lock that cannot be read yet (created, content not written) counts as beating at its file time.
    """
    try:
        text = path.read_text(encoding="utf-8")
        modified = path.stat().st_mtime
    except FileNotFoundError:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"heartbeat": modified}
