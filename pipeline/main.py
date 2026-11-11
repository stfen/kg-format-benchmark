"""Graph slice -> 3 LLMs -> every representation of the slice, for a single question.

usage:
  python pipeline/main.py                                   # first BioStrat-QA question
  python pipeline/main.py --benchmark HiddenPathQA --index 3
  python pipeline/main.py --id latamqa-cine-48412 --benchmark LatamQA-Cine
  python pipeline/main.py --models Qwen/Qwen2.5-0.5B-Instruct --formats edge_list json

Slices come from poc/slices.py (data/slices/*.jsonl); formats, prompts and scoring are
reused from poc/formats.py and poc/run.py. Output: pipeline/results/<question id>.json
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "poc"))
from formats import FORMATS  # noqa: E402
from run import SYSTEM, build_prompt, score_question  # noqa: E402
from slices import OUT as SLICES_DIR, SLICES  # noqa: E402

# three small open models from different families that fit a 6 GB GPU in fp16
DEFAULT_MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "unsloth/Llama-3.2-1B-Instruct",  # ungated mirror of meta-llama/Llama-3.2-1B-Instruct
    "allenai/OLMo-2-0425-1B-Instruct",
]
CONDITIONS = ["no_kg", *FORMATS]


def load_question(benchmark, index=0, qid=None):
    """Stage 1: one question with its graph slice."""
    rows = [json.loads(l) for l in (SLICES_DIR / f"{benchmark}.jsonl").read_text(encoding="utf-8").splitlines()]
    if qid is None:
        return rows[index]
    return next(r for r in rows if r["id"] == qid)


def represent(q, conditions):
    """Stage 2: the same slice rendered as every requested representation (prompt text)."""
    return {cond: build_prompt(q, cond) for cond in conditions}


class LLM:
    def __init__(self, name, device):
        self.name, self.device = name, device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def _inputs(self, prompt):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        try:
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        except Exception:  # some chat templates reject a system role
            msgs = [{"role": "user", "content": f"{SYSTEM}\n\n{prompt}"}]
            return self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)

    def generate(self, prompt, max_new_tokens=48):
        ids = self._inputs(prompt).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        n_in = ids["input_ids"].shape[1]
        return self.tok.decode(out[0, n_in:], skip_special_tokens=True).strip(), n_in

    def close(self):
        del self.model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


def ask_models(q, prompts, models, device):
    """Stage 3: every model answers every representation; models are loaded one at a time."""
    rows = []
    for name in models:
        t0 = time.time()
        print(f"loading {name} ...", flush=True)
        llm = LLM(name, device)
        for cond, prompt in prompts.items():
            pred, n_tok = llm.generate(prompt)
            hit1, f1 = score_question(pred, q)
            rows.append({"model": name, "format": cond, "prediction": pred, "hits@1": hit1, "f1": f1,
                         "prompt_tokens": n_tok})
            print(f"  {cond:17s} {'OK ' if hit1 else 'ERR'} {pred[:70]!r}", flush=True)
        llm.close()
        print(f"  ({time.time() - t0:.0f}s)")
    return rows


def print_matrix(rows, models, conditions):
    short = {m: m.split("/")[-1][:24] for m in models}
    print("\nHits@1  " + "".join(f"{c:>17s}" for c in conditions))
    for m in models:
        cells = {r["format"]: r["hits@1"] for r in rows if r["model"] == m}
        print(f"{short[m]:24s}" + "".join(f"{cells[c]:>17.0f}" for c in conditions))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=list(SLICES), default="BioStrat-QA")
    ap.add_argument("--index", type=int, default=0, help="question position in the slice")
    ap.add_argument("--id", help="question id (overrides --index)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--formats", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = ap.parse_args()

    q = load_question(args.benchmark, args.index, args.id)
    print(f"[{args.benchmark}] {q['id']}\nQ: {q['question']}\nGold: {q['answers']}  "
          f"({len(q['subgraph'])} triples)\n")
    prompts = represent(q, args.formats)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = ask_models(q, prompts, args.models, device)
    print_matrix(rows, args.models, args.formats)

    out = ROOT / "results" / f"{q['id']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"benchmark": args.benchmark, "question": q, "prompts": prompts, "results": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
