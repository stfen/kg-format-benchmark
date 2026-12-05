"""Show one question of a run in detail: its prompts and every model's reply under every condition."""

import json
import textwrap

from kg_format_benchmark.pipeline.run_dir import RunDirectory
from kg_format_benchmark.pipeline.summary import predictions_frame

REPLY_WIDTH = 70


def describe_question(run_dir: RunDirectory, question_id: str, with_prompts: bool = False) -> str:
    """A text report of one question: gold answer, then per model and condition the reply, what was parsed and the score."""
    frame = predictions_frame(run_dir)
    rows = frame[frame["question_id"] == question_id] if not frame.empty else frame
    if rows.empty:
        raise ValueError(f"no predictions for question {question_id!r} in {run_dir.path}")
    first = rows.iloc[0]
    lines = [f"{first['benchmark']} / {question_id} ({first['kind']}, {first['subgraph_triples']} triples)",
             f"gold: {', '.join(first['gold'])}"]
    aliases = first.get("gold_aliases")
    aliases = aliases if isinstance(aliases, dict) else {}  # missing in runs from before answer aliases
    lines += [f"aliases: {answer} = {', '.join(names)}" for answer, names in aliases.items()] + [""]
    if with_prompts:
        with open(run_dir.file(RunDirectory.PROMPTS), encoding="utf-8") as prompt_lines:
            for prompt in map(json.loads, prompt_lines):
                if prompt["question_id"] == question_id:
                    lines += [f"--- prompt: {prompt['condition']} ---", prompt["user"], ""]
    for model, model_rows in rows.groupby("model", sort=False):
        lines.append(model)
        for row in model_rows.sort_values("condition").itertuples():
            alias_hits = getattr(row, "hits_at_1_alias", row.hits_at_1)
            outcome = f"error: {row.error}" if row.error else f"hits={row.hits_at_1:.0f} alias={alias_hits:.0f} f1={row.f1:.2f}"
            reply = textwrap.shorten(str(row.reply), REPLY_WIDTH, placeholder=" …")
            lines.append(f"  {row.condition:16s} {outcome:20s} tokens={row.prompt_tokens}  parsed={list(row.parsed)}  {reply!r}")
        lines.append("")
    return "\n".join(lines)
