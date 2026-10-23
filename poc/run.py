"""PoC: does the KG format in the prompt change LLM accuracy?

usage: python run.py [--n 50] [--model Qwen/Qwen2.5-1.5B-Instruct]
"""
import argparse
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import load_all
from formats import FORMATS

OUT = Path(__file__).parent / "results"
SYSTEM = "You are a question answering assistant."
PROMPT_KG = (
    "Below are facts from a knowledge graph, written as {fmt}.\n\n{ctx}\n\n"
    "Using these facts, answer the question.\nQuestion: {q}\n"
    "Reply with only the answer entity name(s), most likely first, separated by ' | '. No explanation."
)
PROMPT_NO_KG = (
    "Answer the question from your own knowledge.\nQuestion: {q}\n"
    "Reply with only the answer entity name(s), most likely first, separated by ' | '. No explanation."
)
FMT_NAMES = {"edge_list": "an edge list of (subject, relation, object) triples",
             "natural_language": "natural-language sentences",
             "json": "JSON", "turtle": "RDF Turtle"}


def norm(s):
    # punctuation and '_' become spaces so Turtle IRIs (Hooker_s) match labels (Hooker's)
    s = re.sub(r"[\W_]+", " ", s.lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def score(pred, golds):
    preds = [norm(p) for p in pred.split("|") if norm(p)]
    gold = {norm(g) for g in golds}
    hit1 = float(bool(preds) and preds[0] in gold)
    tp = len(set(preds) & gold)
    p = tp / len(set(preds)) if preds else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return hit1, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="questions per benchmark")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print("loading data ...")
    benches = load_all(args.n, args.seed)
    for b, qs in benches.items():
        print(f"  {b}: {len(qs)} questions, avg {sum(len(q['subgraph']) for q in qs) / len(qs):.0f} triples")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def generate(prompt):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip(), ids["input_ids"].shape[1]

    OUT.mkdir(exist_ok=True)
    rows = []
    conditions = ["no_kg"] + list(FORMATS)
    t0 = time.time()
    with open(OUT / "predictions.jsonl", "w", encoding="utf-8") as f:
        for bench, qs in benches.items():
            for cond in conditions:
                for q in qs:
                    if cond == "no_kg":
                        prompt = PROMPT_NO_KG.format(q=q["question"])
                    else:
                        prompt = PROMPT_KG.format(fmt=FMT_NAMES[cond], ctx=FORMATS[cond](q["subgraph"]), q=q["question"])
                    pred, n_tok = generate(prompt)
                    hit1, f1 = score(pred, q["answers"])
                    row = {"benchmark": bench, "format": cond, "id": q["id"], "question": q["question"],
                           "answers": q["answers"], "prediction": pred, "hits@1": hit1, "f1": f1, "prompt_tokens": n_tok}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                df = pd.DataFrame([r for r in rows if r["benchmark"] == bench and r["format"] == cond])
                print(f"  {bench:12s} {cond:17s} Hits@1={df['hits@1'].mean():.2f} F1={df['f1'].mean():.2f} "
                      f"tokens={df['prompt_tokens'].mean():.0f}  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    summary = (df.groupby(["benchmark", "format"], sort=False)
                 .agg(hits1=("hits@1", "mean"), f1=("f1", "mean"), tokens=("prompt_tokens", "mean"), n=("id", "count"))
                 .reset_index())
    summary.to_csv(OUT / "summary.csv", index=False)
    with open(OUT / "examples.txt", "w", encoding="utf-8") as f:
        q = benches["MetaQA-2hop"][0]
        f.write(f"Question: {q['question']}\nGold: {q['answers']}\n\n")
        for name, fn in FORMATS.items():
            f.write(f"===== {name} =====\n{fn(q['subgraph'][:8])}\n\n")
    write_report(summary, args, benches)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


def write_report(summary, args, benches):
    def cell(v, best):
        return f'<td{" style=\"font-weight:bold;background:#e6f4ea\"" if v == best else ""}>{v:.2f}</td>'

    parts = []
    for metric, label in [("hits1", "Hits@1"), ("f1", "F1"), ("tokens", "Avg prompt tokens")]:
        pv = summary.pivot(index="format", columns="benchmark", values=metric).reindex(summary["format"].unique())
        pv = pv[list(benches)]
        pv["Average"] = pv.mean(axis=1)
        head = "".join(f"<th>{c}</th>" for c in pv.columns)
        body = ""
        for fmt, r in pv.iterrows():
            body += f"<tr><td><code>{fmt}</code></td>"
            for c in pv.columns:
                col = pv[c] if metric == "tokens" else pv[c].drop("no_kg", errors="ignore")
                best = None if metric == "tokens" else col.max()
                body += cell(r[c], best) if metric != "tokens" else f"<td>{r[c]:.0f}</td>"
            body += "</tr>"
        parts.append(f"<h2>{label}</h2><table><tr><th>Format</th>{head}</tr>{body}</table>")

    ex = Path(OUT / "examples.txt").read_text(encoding="utf-8")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>KG format PoC results</title>
<link rel="stylesheet" href="../../reports/style.css"></head><body>
<header class="top"><h1>PoC: KG representation vs LLM accuracy</h1>
<p>Model: <code>{html.escape(args.model)}</code> · {args.n} questions per benchmark · seed {args.seed} · greedy decoding</p></header>
<main style="max-width:1000px;margin:auto;padding:1rem">
<div class="callout key">Same question, same subgraph (answer paths + random distractors, ~40 triples), only the format changes.
<code>no_kg</code> = closed-book baseline (no facts given). Best format per benchmark is highlighted.</div>
{''.join(parts)}
<h2>What the formats look like (first 8 triples of one MetaQA subgraph)</h2><pre>{html.escape(ex)}</pre>
</main></body></html>"""
    (OUT / "report.html").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    main()
