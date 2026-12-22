"""Replay the loop guard on the stored reasoning of a run, to see what it would have caught and saved.

Meant for tuning the guard's settings on runs made without it: each stored thinking trace is tokenized again
with its model's tokenizer and checked the way `llm.loops.LoopCriteria` checks a running generation.
"""

from collections.abc import Callable, Iterable, Mapping
from functools import cache
from typing import Any

import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from kg_format_benchmark.llm.budget_forcing import DEFAULT_THINKING_BUDGET
from kg_format_benchmark.llm.loops import LoopGuard, first_detection
from kg_format_benchmark.pipeline.run_dir import row_key

type Tokenize = Callable[[str, str], list[int]]  # (model Hub id, text) -> token ids
GROUP_COLUMNS = ["model", "condition"]
SAVED_AT_BUDGET = f"saved_at_{DEFAULT_THINKING_BUDGET}"


def model_token_ids(model_name: str, text: str) -> list[int]:
    """`text` as token ids of the model's own tokenizer (downloaded the first time), without special tokens added."""
    return _tokenizer(model_name).encode(text, add_special_tokens=False)


@cache
def _tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    """The model's tokenizer, loaded once per model."""
    return AutoTokenizer.from_pretrained(model_name)


def replay_rows(records: Iterable[Mapping[str, Any]], tokenize: Tokenize, guard: LoopGuard) -> pd.DataFrame:
    """One row per stored thinking trace (the latest attempt of each generation): where the guard would have stopped.

    `stopped_at` is the generated token count at the stop (NaN: no loop), `saved_in_run` the thinking tokens it
    would have saved in this run, and `saved_at_<budget>` those it saves if the loop had gone on to the default
    thinking budget.
    """
    latest = {row_key(row): row for row in records}
    rows = []
    for row in latest.values():
        if not row.get("reasoning"):
            continue
        token_ids = tokenize(row["model_name"], row["reasoning"])
        generated = row.get("reasoning_tokens_generated") or row.get("reasoning_tokens") or len(token_ids)
        detection = first_detection(token_ids, guard)
        rows.append(
            {
                "model": row["model"],
                "condition": row["condition"],
                "loop": detection is not None,
                "period": detection.loop.period if detection else None,
                "stopped_at": detection.at_token if detection else None,
                "saved_in_run": max(0, generated - detection.at_token) if detection else 0,
                SAVED_AT_BUDGET: max(0, DEFAULT_THINKING_BUDGET - detection.at_token) if detection else 0,
            }
        )
    frame = pd.DataFrame(rows)
    return frame.astype({"period": float, "stopped_at": float}) if rows else frame


def loop_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model and condition, plus one `all` row per model: traces, loops found, their rate and the tokens saved."""
    if rows.empty:
        return rows
    totals = rows.assign(condition="all")
    table = (
        pd.concat([rows, totals])
        .groupby(GROUP_COLUMNS, sort=False)
        .agg(
            traces=("loop", "size"),
            loops=("loop", "sum"),
            loop_rate=("loop", "mean"),
            mean_period=("period", "mean"),
            mean_stopped_at=("stopped_at", "mean"),
            saved_in_run=("saved_in_run", "sum"),
            **{SAVED_AT_BUDGET: (SAVED_AT_BUDGET, "sum")},
        )
    )
    return table.reset_index()
