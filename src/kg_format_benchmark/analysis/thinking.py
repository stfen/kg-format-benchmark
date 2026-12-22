"""How thinking ended per format (D3): loop rate, `thinking_stop` counts, and Hits@1 with and without a loop."""

import pandas as pd

from kg_format_benchmark.analysis.frame import CELL_COLUMNS, ordered
from kg_format_benchmark.llm.budget_forcing import ThinkingStop


def thinking_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per cell, over the replies with a thinking block: how many, the loop rate, each `thinking_stop` and Hits@1.

    Empty for runs without thinking.
    """
    rows = frame[frame["thinking_stop"].notna()]
    table = []
    for cell, group in rows.groupby(CELL_COLUMNS, sort=False):
        looped = group["thinking_stop"] == ThinkingStop.LOOP
        table.append(
            {
                **dict(zip(CELL_COLUMNS, cell, strict=True)),
                "replies": len(group),
                "loop_rate": looped.mean(),
                **{f"thinking_{stop}": int((group["thinking_stop"] == stop).sum()) for stop in ThinkingStop},
                "reasoning_tokens_generated": group["reasoning_tokens_generated"].fillna(group["reasoning_tokens"]).mean(),
                "hits_at_1_looped": group.loc[looped, "hits_at_1"].mean(),
                "hits_at_1_not_looped": group.loc[~looped, "hits_at_1"].mean(),
            }
        )
    return ordered(pd.DataFrame(table))
