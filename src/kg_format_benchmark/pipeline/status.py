"""`kgfb status`: how far a run is per model and benchmark, how long the rest will take, and who works on it."""

import time
from typing import Any

import pandas as pd

from kg_format_benchmark.pipeline.canary import prompt_sha256
from kg_format_benchmark.pipeline.locks import read_lock
from kg_format_benchmark.pipeline.merge import conflict_lines, union_rows
from kg_format_benchmark.pipeline.run_dir import RunDirectory, row_key
from kg_format_benchmark.pipeline.runner import plan_tasks, select_questions


def status_table(run_dir: RunDirectory) -> pd.DataFrame:
    """Per model and benchmark: units done, total and failed, generations still to do, and the ETA in hours.

    A unit whose prompt the model already answered costs nothing (it reuses the reply), so the generations to do
    count distinct new prompts. The ETA uses the model's mean seconds per generation so far (empty before the first).
    """
    config = run_dir.read_config()
    tasks = plan_tasks(select_questions(config), config)
    rows = union_rows(run_dir.read_predictions()).rows
    by_key = {row_key(row): row for row in rows}
    table: list[dict[str, Any]] = []
    for model in config.models:
        answered = {
            prompt_sha256(task.prompt)
            for task in tasks
            if (row := by_key.get(task.key(model))) is not None and row["error"] is None
        }
        seconds = _mean_seconds(rows, model.key)
        for benchmark in config.benchmarks:
            benchmark_tasks = [task for task in tasks if task.benchmark == benchmark]
            outcomes = [by_key.get(task.key(model)) for task in benchmark_tasks]
            to_do = {prompt_sha256(task.prompt) for task, row in zip(benchmark_tasks, outcomes, strict=True) if _open(row)}
            generations = len(to_do - answered)
            table.append(
                {
                    "model": model.key,
                    "benchmark": str(benchmark),
                    "done": sum(row is not None and row["error"] is None for row in outcomes),
                    "total": len(benchmark_tasks),
                    "failed": sum(row is not None and row["error"] is not None for row in outcomes),
                    "generations_to_do": generations,
                    "seconds_per_generation": seconds,
                    "eta_hours": None if seconds is None else generations * seconds / 3600,
                }
            )
    return pd.DataFrame(table)


def status_report(run_dir: RunDirectory, now: float | None = None) -> str:
    """The status table, the total ETA, the live locks, the latest session per station and conflicting duplicates."""
    table = status_table(run_dir)
    now = time.time() if now is None else now
    done, total = int(table["done"].sum()), int(table["total"].sum())
    lines = [f"{run_dir.path}: {done}/{total} units done", "", table.to_string(index=False, float_format="{:.2f}".format), ""]
    if table["eta_hours"].notna().any():
        lines.append(f"ETA: {table['eta_hours'].sum():.1f} GPU hours for the models with a measured speed")
    for path in sorted(run_dir.file(RunDirectory.LOCKS_DIR).glob("*.lock")):
        holder = read_lock(path) or {}
        age = now - holder.get("heartbeat", now)
        lines.append(f"lock {path.stem}: {holder.get('station')} pid {holder.get('pid')}, heartbeat {age:.0f}s ago")
    latest = {session.get("station"): session for session in run_dir.read_sessions()}
    lines += [
        f"station {station}: {session.get('status')} ({session.get('reason')}), {session.get('units_done')} units, "
        f"started {session.get('started_at')}, stopped {session.get('stopped_at')}"
        for station, session in latest.items()
    ]
    lines += conflict_lines(union_rows(run_dir.read_predictions()))
    return "\n".join(lines)


def _open(row: dict[str, Any] | None) -> bool:
    """Whether a unit still has to be done (no row, or only a failed one)."""
    return row is None or row["error"] is not None


def _mean_seconds(rows: list[dict[str, Any]], model_key: str) -> float | None:
    """The model's mean seconds per generation (reused replies left out), or None before its first generation."""
    seconds = [
        row["seconds"]
        for row in rows
        if row["model"] == model_key and row["error"] is None and not row.get("reused_from") and row.get("seconds") is not None
    ]
    return sum(seconds) / len(seconds) if seconds else None
