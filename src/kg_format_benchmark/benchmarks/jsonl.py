"""Read and write JSONL files: raw benchmark rows and built slices of questions."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from kg_format_benchmark.models.questions import (
    Question,
    question_from_dict,
    question_to_dict,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse a JSONL file into one dict per non-empty line."""
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def write_slice(path: Path, questions: Iterable[Question]) -> None:
    """Write questions to a JSONL file, one question per line, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as output:
        output.writelines(json.dumps(question_to_dict(question), ensure_ascii=False) + "\n" for question in questions)


def read_slice(path: Path) -> list[Question]:
    """Read a JSONL file written by `write_slice` back into questions; a slice of another schema raises `ValueError`."""
    try:
        return [question_from_dict(row) for row in read_jsonl(path)]
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
