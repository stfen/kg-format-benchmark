"""The canary: 8 fixed prompts answered without thinking at the start of every session, compared across sessions.

The first session of a model writes its replies to `canary/<model>.jsonl`; every later session (on any station)
answers the same prompts and compares. Under greedy decoding a different reply means that the model or the software
and hardware below it differ between the sessions, so their results may not be comparable.
"""

import hashlib
import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kg_format_benchmark.llm import LLM
from kg_format_benchmark.pipeline.logging_setup import LOGGER_NAME
from kg_format_benchmark.pipeline.naming import slugify
from kg_format_benchmark.pipeline.run_dir import read_rows, write_exclusive
from kg_format_benchmark.prompts import Prompt

logger = logging.getLogger(f"{LOGGER_NAME}.canary")
CANARY_SIZE = 8
COMPARED = ("unit", "prompt_sha256", "reply", "error")


def canary_file_name(model_key: str) -> str:
    """The canary file of a model in the run folder's `canary/`, safe for file names."""
    return f"{slugify(model_key)}.jsonl"


def prompt_sha256(prompt: Prompt) -> str:
    """Checksum of a prompt's text: equal prompts get the same reply under greedy decoding."""
    return hashlib.sha256(f"{prompt.system}\0{prompt.user}".encode()).hexdigest()


def check_canary(llm: LLM, prompts: Sequence[tuple[str, Prompt]], path: Path, writer: dict[str, str]) -> dict[str, Any]:
    """Answer the canary `prompts` (unit label, prompt) without thinking and compare with the reference at `path`.

    The first session to get here writes the reference. Returns the session manifest's entry: which session wrote
    the reference, how many prompts were checked and every mismatch (logged as a warning too).
    """
    with _without_thinking(llm):
        rows = [_canary_row(llm, index, label, prompt) | writer for index, (label, prompt) in enumerate(prompts)]
    if write_exclusive(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)):
        return {"reference": _writer(writer), "checked": len(rows), "mismatches": []}
    reference = read_rows(path)
    source = _writer(reference[0]) if reference else None
    mismatches = [
        {"index": index, "unit": row["unit"], "expected": expected["reply"], "got": row["reply"], "error": row["error"]}
        for index, (expected, row) in enumerate(zip(reference, rows, strict=False))
        if any(expected.get(field) != row[field] for field in COMPARED)
    ]
    mismatches += [{"index": index, "missing": True} for index in range(len(reference), len(rows))]
    if mismatches:
        logger.warning("%s: canary differs from %s in %d of %d prompts", path.name, source, len(mismatches), len(rows))
    return {"reference": source, "checked": len(rows), "mismatches": mismatches}


def _canary_row(llm: LLM, index: int, label: str, prompt: Prompt) -> dict[str, Any]:
    """One canary prompt's reply (or error) with the prompt's checksum."""
    row: dict[str, Any] = {"index": index, "unit": label, "prompt_sha256": prompt_sha256(prompt), "reply": None, "error": None}
    try:
        generation = llm.generate(prompt)
    except Exception as error:
        logger.exception("canary %d (%s) failed", index, label)
        return row | {"error": repr(error)}
    return row | {"reply": generation.text, "completion_tokens": generation.completion_tokens}


@contextmanager
def _without_thinking(llm: LLM) -> Iterator[None]:
    """Switch the model's thinking off for the block (the canary must be cheap and the same for every model)."""
    thinking = llm.thinking
    llm.thinking = False
    try:
        yield
    finally:
        llm.thinking = thinking


def _writer(row: dict[str, Any]) -> str:
    """`station/session` of a canary row."""
    return f"{row.get('station')}/{row.get('session')}"
