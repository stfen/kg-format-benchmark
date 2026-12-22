"""Which work a session does and when it stops: models, shard, work order, deadline and stop signals (D8).

Within a model the work goes round-robin over the benchmarks, question by question, with every variant and
condition of a question together, so a session that stops at any point leaves complete paired blocks.
"""

import hashlib
import logging
import signal
import socket
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from types import FrameType
from typing import Any, Self

from kg_format_benchmark.pipeline.config import ModelSpec, RunConfig
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME
from kg_format_benchmark.pipeline.naming import model_alias, slugify

logger = logging.getLogger(f"{LOGGER_NAME}.schedule")
SAFETY_FACTOR = 1.5  # a unit is started only if 1.5 x the mean unit time still fits before the deadline
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)

type Clock = Callable[[], datetime]


def local_now() -> datetime:
    """The current local time, with its time zone."""
    return datetime.now().astimezone()


def station_name() -> str:
    """This machine's host name, safe for file names."""
    return slugify(socket.gethostname())


@dataclass(frozen=True)
class Shard:
    """Part `index` of `count` (1-based, written `K/N`): the questions whose stable hash falls into this part."""

    index: int
    count: int

    def __post_init__(self) -> None:
        """Reject parts outside 1..count."""
        if not 1 <= self.index <= self.count:
            raise ValueError(f"shard {self.index}/{self.count}: K must be between 1 and N")

    @classmethod
    def parse(cls, text: str) -> "Shard":
        """Read `K/N`, e.g. `2/3`."""
        index, separator, count = text.partition("/")
        if not (separator and index.isdigit() and count.isdigit()):
            raise ValueError(f"shard {text!r}: write it as K/N, e.g. 1/2")
        return cls(int(index), int(count))

    def contains(self, benchmark: str, question_id: str) -> bool:
        """Whether a question's units belong to this part."""
        return question_hash(benchmark, question_id) % self.count == self.index - 1

    def __str__(self) -> str:
        """`K/N`."""
        return f"{self.index}/{self.count}"


def question_hash(benchmark: str, question_id: str) -> int:
    """A hash of the question part of a work-unit key, the same on every machine and run (unlike `hash`)."""
    digest = hashlib.sha256(f"{benchmark}\0{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class SessionOptions:
    """How one session works on a run folder.

    `models`: model keys or aliases to run (None: every model of the config); `shard`: only this part of the
    questions; `deadline`: no unit is started that would likely end after it; `station`: the name in file names
    and records; `clock`: the time source (tests pass a fake one).
    """

    models: tuple[str, ...] | None = None
    shard: Shard | None = None
    deadline: datetime | None = None
    station: str = field(default_factory=station_name)
    clock: Clock = local_now

    def describe(self) -> dict[str, Any]:
        """The options as plain values, for the session manifest."""
        return {
            "models": list(self.models) if self.models is not None else None,
            "shard": str(self.shard) if self.shard is not None else None,
            "deadline": self.deadline.isoformat(timespec="seconds") if self.deadline is not None else None,
        }


def select_models(config: RunConfig, wanted: Sequence[str] | None) -> list[ModelSpec]:
    """The config's models this session runs, in config order: all of them, or those named by key or alias."""
    if wanted is None:
        return list(config.models)
    names = {name: model for model in config.models for name in (model.key, model_alias(model))}
    unknown = [name for name in wanted if name not in names]
    if unknown:
        raise ValueError(f"unknown models {unknown}; the config has {sorted(names)}")
    chosen = {names[name].key for name in wanted}
    return [model for model in config.models if model.key in chosen]


def round_robin[Item](groups: Iterable[Sequence[Item]]) -> list[Item]:
    """The first item of every group, then the second of every group, and so on; used-up groups drop out."""
    groups = list(groups)
    longest = max((len(group) for group in groups), default=0)
    return [group[position] for position in range(longest) for group in groups if position < len(group)]


def deadline_from(until: str | None, max_hours: float | None, now: datetime) -> datetime | None:
    """The earlier of the next `until` (`HH:MM` local time, tomorrow if it has passed today) and `now + max_hours`."""
    deadlines: list[datetime] = []
    if until is not None:
        clock_time = time.fromisoformat(until)
        today = now.replace(hour=clock_time.hour, minute=clock_time.minute, second=0, microsecond=0)
        deadlines.append(today if today > now else today + timedelta(days=1))
    if max_hours is not None:
        deadlines.append(now + timedelta(hours=max_hours))
    return min(deadlines, default=None)


class Pacer:
    """Decides before each unit whether it still fits: not if `now + 1.5 x mean unit seconds` passes the deadline."""

    def __init__(self, deadline: datetime | None, clock: Clock, seconds: Iterable[float] = ()):
        """Pace against `deadline` (None: never stop), starting from earlier unit times `seconds` if there are any."""
        self.deadline = deadline
        self.clock = clock
        self.seconds = list(seconds)

    @property
    def mean_seconds(self) -> float:
        """The mean time of a generated unit so far (0 before the first one)."""
        return sum(self.seconds) / len(self.seconds) if self.seconds else 0.0

    def has_time(self, units: int = 1) -> bool:
        """Whether `units` more units (generated together) are likely to end before the deadline."""
        if self.deadline is None:
            return True
        return self.clock() + timedelta(seconds=SAFETY_FACTOR * self.mean_seconds * units) < self.deadline

    def record(self, seconds: float) -> None:
        """Add the time of a unit that was generated (reused replies take no time and are not added)."""
        self.seconds.append(seconds)


class StopRequests:
    """SIGINT and SIGTERM ask the session to stop after the current unit; a second signal aborts at once.

    Use it as a context manager: the handlers are installed only in the main thread and restored at the end.
    """

    def __init__(self) -> None:
        """No stop requested yet."""
        self.signal_name: str | None = None
        self._previous: dict[int, Any] = {}

    @property
    def requested(self) -> bool:
        """Whether a signal asked to stop."""
        return self.signal_name is not None

    def __enter__(self) -> Self:
        """Install the handlers (only possible in the main thread)."""
        if threading.current_thread() is threading.main_thread():
            self._previous = {number: signal.signal(number, self._handle) for number in STOP_SIGNALS}
        return self

    def __exit__(self, *exception: object) -> None:
        """Restore the previous handlers."""
        for number, handler in self._previous.items():
            signal.signal(number, handler)
        self._previous = {}

    def _handle(self, number: int, frame: FrameType | None) -> None:
        """The first signal asks to stop after the current unit; the second aborts with `KeyboardInterrupt`."""
        if self.requested:
            raise KeyboardInterrupt(f"second stop signal ({signal.Signals(number).name})")
        self.signal_name = signal.Signals(number).name
        logger.warning("%s: stopping after the current unit (send it again to abort)", self.signal_name)
