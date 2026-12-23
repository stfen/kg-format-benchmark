"""Does cutting looping thoughts cost correct answers? Repeats the looped prompts of a benchmark run without the guard.

Reads the `hf` thinking replies of `scripts/bench_throughput.py` (`--reference`), takes the prompts whose thinking the
loop guard stopped, and answers them again with the guard off, so thinking runs until the model closes it or the
budget ends. The full traces are stored: whether a guard with other settings would fire, and where, can then be
replayed with `llm.loops.first_detection` without generating again.

    uv run python scripts/check_loop_guard.py --model Qwen/Qwen3.5-2B --reference runs/throughput/ac-Qwen3.5-2B.jsonl \
        --output runs/throughput/noguard-Qwen3.5-2B.jsonl
"""

import argparse
import json
from pathlib import Path

from bench_throughput import environment, reply_records, slice_prompts

from kg_format_benchmark.llm.huggingface import HuggingFaceLLM
from kg_format_benchmark.pipeline.canary import prompt_sha256


def main() -> None:
    """Answer every looped reference prompt without the guard and append one record per reply to the output."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True, help="output of bench_throughput.py with hf thinking replies")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slices-dir", type=Path, default=Path("data/slices"))
    parser.add_argument("--limit", type=int, help="only the first prompts, for a smoke test")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.reference.read_text(encoding="utf-8").splitlines() if line.strip()]
    looped = [
        row
        for row in rows
        if row["kind"] == "reply" and row["backend"] == "hf" and row["model"] == args.model and row["thinking_stop"] == "loop"
    ][: args.limit]
    if not looped:
        raise SystemExit(f"{args.reference} has no looped hf replies of {args.model}")
    prompts = slice_prompts(args.slices_dir, max(row["index"] for row in looped) + 1)
    if any(prompt_sha256(prompts[row["index"]].prompt) != row["prompt_sha256"] for row in looped):
        raise SystemExit(f"{args.reference} was made from other prompts than {args.slices_dir} gives")

    llm = HuggingFaceLLM(args.model, thinking=True, loop_guard=None)
    common = {"model": args.model, "backend": "hf", "batch_size": 1, "loop_guard": None}
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(environment(args)) + "\n")
        for row in looped:
            prompt = prompts[row["index"]]
            [record] = reply_records(common, [prompt], [llm.generate(prompt.prompt)], thinking=True)
            record |= {
                "index": row["index"],
                "guarded_text": row["text"],
                "guarded_hits_at_1": row["hits_at_1"],
                "same_until_the_loop": record["reasoning"].startswith(row["reasoning"]),
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            print(
                f"{row['index']}: {record['thinking_stop']} after {record['completion_tokens']} tokens, "
                f"Hits@1 {row['hits_at_1']:.0f} -> {record['hits_at_1']:.0f}",
                flush=True,
            )
    print(f"written to {args.output}")


if __name__ == "__main__":
    main()
