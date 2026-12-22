"""Show one question of a run in detail: its prompts and every model's reply under every condition."""

import json
import textwrap
from typing import Any

import pandas as pd

from kg_format_benchmark.models.variants import LEGACY_VARIANT_ID
from kg_format_benchmark.pipeline.run_dir import RunDirectory
from kg_format_benchmark.pipeline.summary import predictions_frame

REPLY_WIDTH = 70


def describe_question(run_dir: RunDirectory, question_id: str, with_prompts: bool = False) -> str:
    """A text report of one question: gold answer, then per model and condition the reply, what was parsed and the score."""
    frame = predictions_frame(run_dir)
    rows = frame[frame["question_id"] == question_id] if not frame.empty else frame
    if rows.empty:
        raise ValueError(f"no predictions for question {question_id!r} in {run_dir.path}")
    lines = [*_question_lines(rows.iloc[0], question_id), ""]
    if with_prompts:
        lines += _prompt_lines(run_dir, question_id)
    for model, model_rows in rows.groupby("model", sort=False):
        lines.append(str(model))
        lines += [_reply_line(row) for row in model_rows.sort_values(["variant", "condition"]).itertuples()]
        lines.append("")
    return "\n".join(lines)


def _question_lines(first: pd.Series, question_id: str) -> list[str]:
    """The question's benchmark, kind, subgraph size, gold answers and their accepted aliases."""
    aliases = first.get("gold_aliases")
    aliases = aliases if isinstance(aliases, dict) else {}  # missing in runs from before answer aliases
    return [
        f"{first['benchmark']} / {question_id} ({first['kind']}, {first['subgraph_triples']} triples)",
        f"gold: {', '.join(first['gold'])}",
        *(f"aliases: {answer} = {', '.join(names)}" for answer, names in aliases.items()),
    ]


def _prompt_lines(run_dir: RunDirectory, question_id: str) -> list[str]:
    """The user message of the question under every variant and condition, as saved in the run's prompts file."""
    lines: list[str] = []
    with open(run_dir.file(RunDirectory.PROMPTS), encoding="utf-8") as prompt_lines:
        for prompt in map(json.loads, prompt_lines):
            if prompt["question_id"] == question_id:
                variant = prompt.get("variant", LEGACY_VARIANT_ID)
                lines += [f"--- prompt: {variant} {prompt['condition']} ---", prompt["user"], ""]
    return lines


def _reply_line(row: Any) -> str:
    """One prediction: variant, condition, scores (or the error), prompt tokens, what was parsed and the shortened reply."""
    alias_hits = getattr(row, "hits_at_1_alias", None)
    if alias_hits is None or pd.isna(alias_hits):
        alias_hits = row.hits_at_1
    outcome = f"error: {row.error}" if row.error else f"hits={row.hits_at_1:.0f} alias={alias_hits:.0f} f1={row.f1:.2f}"
    reply = textwrap.shorten(str(row.reply), REPLY_WIDTH, placeholder=" …")
    return (
        f"  {row.variant:8s} {row.condition:16s} {outcome:20s} tokens={row.prompt_tokens}  parsed={list(row.parsed)}  {reply!r}"
    )
