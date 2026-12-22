"""A run folder: the config, manifest, prompts, predictions, summaries and log of one run."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from kg_format_benchmark.models.variants import LEGACY_VARIANT_ID
from kg_format_benchmark.pipeline.config import RunConfig, dump_config, load_saved_config
from kg_format_benchmark.pipeline.records import (
    PredictionKey,
    PredictionRecord,
    PromptRecord,
)


class RunDirectory:
    """Reads and writes the files of one run; predictions are appended line by line, so nothing is lost on a crash."""

    CONFIG = "config.yaml"
    MANIFEST = "manifest.json"
    PROMPTS = "prompts.jsonl"
    PREDICTIONS = "predictions.jsonl"
    SUMMARY_CSV = "summary.csv"
    SUMMARY_MARKDOWN = "summary.md"
    LOG = "run.log"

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

    @property
    def name(self) -> str:
        """The run's name, which is its folder name."""
        return self.path.name

    def file(self, name: str) -> Path:
        """Path of one of the run's files, e.g. `run_dir.file(RunDirectory.LOG)`."""
        return self.path / name

    def write_config(self, config: RunConfig) -> None:
        """Save the exact config of the run, defaults and overrides included."""
        self.file(self.CONFIG).write_text(dump_config(config), encoding="utf-8")

    def read_config(self) -> RunConfig:
        """Load the run's saved config."""
        return load_saved_config(self.file(self.CONFIG))

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """Save the manifest (replaces the previous version)."""
        self.file(self.MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def read_manifest(self) -> dict[str, Any]:
        """Load the manifest, or an empty dict if none was written yet."""
        path = self.file(self.MANIFEST)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def write_prompts(self, prompts: Iterable[PromptRecord]) -> None:
        """Save every prompt of the run (replaces the previous version; prompts do not depend on the model)."""
        with open(self.file(self.PROMPTS), "w", encoding="utf-8") as output:
            output.writelines(json.dumps(prompt.to_dict(), ensure_ascii=False) + "\n" for prompt in prompts)

    def append_prediction(self, record: PredictionRecord) -> None:
        """Append one prediction and flush it to disk immediately."""
        with open(self.file(self.PREDICTIONS), "a", encoding="utf-8") as output:
            output.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def read_predictions(self) -> list[dict[str, Any]]:
        """All prediction rows in the order they were written (a retried generation appears more than once)."""
        path = self.file(self.PREDICTIONS)
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as lines:
            return [json.loads(line) for line in lines if line.strip()]

    def completed_keys(self) -> set[PredictionKey]:
        """Keys of generations that finished without an error; failed ones are retried on resume.

        Rows from before subgraph variants count as variant `LEGACY_VARIANT_ID`, which no new variant matches.
        """
        return {
            (row["benchmark"], row["question_id"], row.get("variant", LEGACY_VARIANT_ID), row["model"], row["condition"])
            for row in self.read_predictions()
            if row["error"] is None
        }
