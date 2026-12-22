"""A session's claim on one model of a run folder (D12): `locks/<model>.lock`, created atomically, kept alive by a heartbeat.

The lock file holds the station, pid and session; it is never rewritten while it exists. Its heartbeat is the file's
modification time, refreshed every minute by a background thread. A lock whose heartbeat is older than 10 minutes
belongs to a session that died: it is stale and the next station takes it over.

Creating a lock is atomic (`O_CREAT | O_EXCL`). Replacing a stale lock and releasing one happen only while holding
the lock's guard file (`<lock>.guard`, also created exclusively), so a takeover and a release never race. A
heartbeat only touches the file, so a late heartbeat after a takeover keeps the new owner's lock alive instead of
overwriting it, and the old owner sees that it lost the lock.
"""

import contextlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME
from kg_format_benchmark.pipeline.naming import slugify
from kg_format_benchmark.pipeline.schedule import Shard

logger = logging.getLogger(f"{LOGGER_NAME}.locks")
HEARTBEAT_SECONDS = 60.0
STALE_SECONDS = 600.0
GUARD_STALE_SECONDS = 60.0  # a guard is held for milliseconds; an older one was left by a crashed session
LOCK_NAME = re.compile(r"(?P<model>.+?)(?:\.shard(?P<index>\d+)of(?P<count>\d+))?\.lock")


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

        A stale lock is replaced under the guard. A live lock of the same model with an overlapping shard
        (another shard count, or sharded vs not sharded) also blocks: the claim is given back.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        holder = self._create()
        if holder is not None:
            holder = self._take_over()
        if holder is not None:
            return holder
        overlapping = self._overlapping_lock()
        if overlapping is not None:
            self._remove_own()
            return overlapping
        self._start_heartbeat()
        return None

    def release(self) -> None:
        """Stop the heartbeat and remove the lock file if it is still this session's."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._remove_own()

    def holds(self) -> bool:
        """Whether the lock file is this session's."""
        holder = read_lock(self.path)
        return holder is not None and all(holder.get(key) == value for key, value in self.owner.items())

    def beat(self) -> None:
        """Refresh the heartbeat, or mark the lock `lost` if another session holds it now."""
        if self.holds():
            with contextlib.suppress(FileNotFoundError):
                _touch(self.path, self.clock())
                return
        self.lost = True
        self._stop.set()
        logger.error("%s: lost the lock to %s", self.path.name, read_lock(self.path))

    def _create(self) -> dict[str, Any] | None:
        """Create the lock file if there is none; None on success, else its current holder."""
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return read_lock(self.path) or {"heartbeat": self.clock()}
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(self._content())
            output.flush()
            os.fsync(output.fileno())
        _touch(self.path, self.clock())
        return None

    def _take_over(self) -> dict[str, Any] | None:
        """Replace the lock if it is stale, under the guard; None on success, else the lock's (live) holder."""
        with _guard(self.path, self.clock) as guarded:
            holder = read_lock(self.path)
            if holder is None:
                return self._create()
            age = self.clock() - holder["heartbeat"]
            if not guarded or age < self.stale_seconds:
                return holder
            logger.warning("%s: taking over a stale lock (heartbeat %.0f s ago): %s", self.path.name, age, holder)
            temporary = self.path.with_name(f"{self.path.name}.{self.owner['station']}-{self.owner['pid']}.tmp")
            temporary.write_text(self._content(), encoding="utf-8")
            _touch(temporary, self.clock())
            os.replace(temporary, self.path)
            return None

    def _remove_own(self) -> None:
        """Delete the lock file under the guard if it is this session's; a busy guard means another session takes it over."""
        with _guard(self.path, self.clock) as guarded:
            if guarded and self.holds():
                self.path.unlink(missing_ok=True)

    def _overlapping_lock(self) -> dict[str, Any] | None:
        """A live lock of the same model whose shard can share questions with this one, or None."""
        own = LOCK_NAME.fullmatch(self.path.name)
        if own is None:
            return None
        for other in sorted(self.path.parent.glob(f"{own['model']}*.lock")):
            match = LOCK_NAME.fullmatch(other.name)
            if other == self.path or match is None or match["model"] != own["model"]:
                continue
            disjoint = own["count"] is not None and own["count"] == match["count"]  # same count, other index
            holder = read_lock(other)
            if not disjoint and holder is not None and self.clock() - holder["heartbeat"] < self.stale_seconds:
                return holder | {"lock": other.name}
        return None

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
        """The lock file's text: its owner."""
        return json.dumps(self.owner) + "\n"


@contextlib.contextmanager
def _guard(lock_path: Path, clock: Callable[[], float]) -> Iterator[bool]:
    """Hold `<lock>.guard` for a takeover or release; yields False if another session holds it."""
    guard = lock_path.with_name(f"{lock_path.name}.guard")
    for _ in range(2):
        try:
            os.close(os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if clock() - guard.stat().st_mtime >= GUARD_STALE_SECONDS:
                    guard.unlink()
                    continue
            break
        _touch(guard, clock())
        try:
            yield True
        finally:
            guard.unlink(missing_ok=True)
        return
    yield False


def _touch(path: Path, seconds: float) -> None:
    """Set a file's modification time (the heartbeat) to `seconds` since the epoch."""
    os.utime(path, (seconds, seconds))


def read_lock(path: Path) -> dict[str, Any] | None:
    """A lock file's owner and `heartbeat` (its modification time), or None if there is none.

    A lock whose content is not written yet counts as its heartbeat only.
    """
    try:
        text = path.read_text(encoding="utf-8")
        modified = path.stat().st_mtime
    except FileNotFoundError:
        return None
    try:
        owner = json.loads(text)
    except json.JSONDecodeError:
        owner = {}
    return {key: value for key, value in owner.items() if key != "heartbeat"} | {"heartbeat": modified}
