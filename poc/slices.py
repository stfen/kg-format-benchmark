"""Download three recent (2026) KG benchmarks and cut a fixed graph slice from each.

usage: python slices.py [--n 100] [--seed 0]   -> data/slices/<name>.jsonl

Every output row has the same schema as data.py items, plus optional keys
`options` (multiple choice) and `answer_hint` (expected answer form):
  {id, question, answers, q_entity, subgraph: [[h, r, t], ...], ...}

Slices:
  BioStrat-QA (medicine, PrimeKG, AdaPath paper 2608.30556)
    test split, 1/2/3-hop stratified, `implicit_query`. Subgraph = reference
    path triples + distractors from the pooled triples of all splits.
  HiddenPathQA (multi-domain Wikidata, 2-6 hops, NeurIPS 2026 D&B, 2611.11802)
    random questions, 5-option multiple choice. Subgraph = gold path triples +
    distractors from the question's released candidate paths (Wikimedia-meta
    relations, Category: pages and unlabelled QIDs dropped).
  LatamQA-Cine (culture/cinema, KGGen graph from Spanish Wikipedia, 2609.18317)
    `cine` category, 4-option multiple choice. Subgraph = triples extracted from
    the question's source article, capped by overlap with question + all options.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
OUT = DATA / "slices"
MAX_TRIPLES = 40

HF = "https://huggingface.co/datasets"
LATAM = "https://media.githubusercontent.com/media/Payblito/KG_RAG-vs-Textual_RAG_LATAM_MCQ/main/DATA/SUBSETS_ES"
FILES = {
    **{f"biostrat/{s}.jsonl": f"{HF}/kjh-0906/biostrat-qa/resolve/main/{s}.jsonl" for s in ["train", "dev", "test"]},
    **{f"hiddenpathqa/{f}": f"{HF}/suminJo/HiddenPathQA/resolve/main/{f}" for f in ["benchmark.jsonl", "question_graphs.jsonl"]},
    "latamqa/cine_articles.csv": f"{LATAM}/ARTICLES_SUBSETS_ES/cine_articles_es_disjoint.csv",
    "latamqa/cine_provenance.json": f"{LATAM}/GRAPHS/cine/provenance/cine_clustered_provenance.json",
}


def download():
    for name, url in FILES.items():
        path = RAW / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        tmp = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=600) as r, open(tmp, "wb") as f:
            r.raise_for_status()
            for i, chunk in enumerate(r.iter_content(1 << 20)):
                if i == 0 and chunk.startswith(b"version https://git-lfs"):
                    raise RuntimeError(f"got a Git LFS pointer instead of data for {url}")
                f.write(chunk)
        tmp.replace(path)


def add_distractors(evidence, pool, near, rng, max_total=MAX_TRIPLES):
    """evidence + distractors (neighbours of evidence nodes first, then random), shuffled.

    A distractor may not share (head, relation) or (relation, tail) with an evidence
    triple, so it cannot introduce an alternative answer.
    """
    ev = list(dict.fromkeys(evidence))
    blocked = {(h, r) for h, r, _ in ev} | {(r, t) for _, r, t in ev}
    ok = lambda t: t not in ev and (t[0], t[1]) not in blocked and (t[1], t[2]) not in blocked
    nodes = {x for h, _, t in ev for x in (h, t)}
    neigh = sorted({t for n in nodes for t in near.get(n, ()) if ok(t)})
    n_extra = max(0, max_total - len(ev))
    extra = rng.sample(neigh, min(n_extra, len(neigh)))
    if len(extra) < n_extra:
        rest = [t for t in rng.sample(pool, min(len(pool), 5 * n_extra)) if ok(t) and t not in extra]
        extra += rest[: n_extra - len(extra)]
    sub = ev + extra
    rng.shuffle(sub)
    return [list(t) for t in sub]


def slice_biostrat(n, seed):
    rows = {s: [json.loads(l) for l in (RAW / f"biostrat/{s}.jsonl").read_text(encoding="utf-8").splitlines()]
            for s in ["train", "dev", "test"]}
    pool = sorted({tuple(t) for rs in rows.values() for r in rs for t in r["triplets"]})
    near = defaultdict(set)
    for t in pool:
        near[t[0]].add(t)
        near[t[2]].add(t)

    rng = random.Random(seed)
    by_hop = defaultdict(list)
    for r in rows["test"]:
        by_hop[r["num_hops"]].append(r)
    picked = []
    for hop in sorted(by_hop):
        rng.shuffle(by_hop[hop])
        picked += by_hop[hop][: n // len(by_hop) + (hop <= n % len(by_hop))]

    out = []
    for r in picked:
        names = {m["id"]: m["name"] for m in r["node_metadata"]}
        answers = sorted({names[i] for i in r["valid_answer_ids"] if i in names} | {r["answer_entity"]["name"]})
        out.append({
            "id": f"biostrat-test-{r['data_id']}", "question": r["implicit_query"], "answers": answers,
            "q_entity": list(r["topic_entities"].values()),
            "subgraph": add_distractors([tuple(t) for t in r["triplets"]], pool, near, rng),
            "num_hops": r["num_hops"], "template_id": r["template_id"],
        })
    return out


HPQA_META_RELATIONS = {"topic's main category", "category's main topic", "described by source",
                       "on focus list of wikimedia project", "said to be the same as", "different from",
                       "topic has template", "maintained by wikiproject"}


def _path_triples(path):
    """'A --> (r1) --> B -->( r2 )--> C' -> [(A, r1, B), (B, r2, C)]."""
    parts = re.split(r"\s*-->\s*\(\s*(.+?)\s*\)\s*-->\s*", path.strip())
    return [(parts[i], parts[i + 1].lower(), parts[i + 2]) for i in range(0, len(parts) - 2, 2)]


def slice_hiddenpathqa(n, seed):
    bench = [json.loads(l) for l in (RAW / "hiddenpathqa/benchmark.jsonl").read_text(encoding="utf-8").splitlines() if l]
    rng = random.Random(seed)
    picked = {r["question_id"]: r for r in rng.sample(bench, min(n, len(bench)))}
    graphs = {}
    with open(RAW / "hiddenpathqa/question_graphs.jsonl", encoding="utf-8") as f:
        for line in f:  # 2 GB file: only parse the sampled questions
            qid = int(re.match(r'\{"question_id":\s*(\d+)', line).group(1))
            if qid in picked:
                graphs[qid] = json.loads(line)["graph"]

    junk = lambda x: re.fullmatch(r"Q\d+", x) or x.startswith(("Category:", "Template:")) or "Wikimedia" in x
    out = []
    for qid, r in picked.items():
        g = graphs[qid]
        gold = [t for s in g["start_graphs"] for p in s["gold_paths"] for t in _path_triples(p)]
        pool = sorted({t for p in g["candidate_paths"] for t in _path_triples(p)
                       if t[1] not in HPQA_META_RELATIONS and not junk(t[0]) and not junk(t[2])})
        near = defaultdict(set)
        for t in pool:
            near[t[0]].add(t)
            near[t[2]].add(t)
        out.append({
            "id": f"hpqa-{qid}", "question": r["question"], "answers": [r["answer"].upper()],
            "q_entity": r["given_entity"], "subgraph": add_distractors(gold, pool, near, rng),
            "options": {k.upper(): r[k] for k in "abcde"},
            "answer_hint": "Reply with only the letter (A, B, C, D or E) of the correct option.",
            "question_type": r["type"], "num_hops": len(set(gold)),
        })
    return out


def _clean(x):
    return re.sub(r'\s+', " ", str(x).replace('"', "")).strip()


def slice_latamqa(n, seed, max_triples=60):
    arts = pd.read_csv(RAW / "latamqa/cine_articles.csv").sample(frac=1, random_state=seed)
    by_art = defaultdict(list)
    for t in json.loads((RAW / "latamqa/cine_provenance.json").read_text(encoding="utf-8")):
        triple = (_clean(t["subject"]), _clean(t["predicate"]), _clean(t["object"]))
        if all(triple):
            for a in t["articles"]:
                by_art[a].append(triple)

    words = lambda s: set(re.findall(r"\w{4,}", s.lower()))
    rng = random.Random(seed)
    out = []
    for r in arts.itertuples():
        triples = list(dict.fromkeys(by_art.get(r.article_id, [])))
        if not triples:
            continue
        opts = [r.answer, r.distractor1, r.distractor2, r.distractor3]
        # rank by overlap with question + all four options, so the cap does not favour the answer
        cue = words(" ".join(map(str, [r.question, *opts])))
        if len(triples) > max_triples:
            triples = sorted(triples, key=lambda t: -len(words(" ".join(t)) & cue))[:max_triples]
        rng.shuffle(triples)
        order = rng.sample(range(4), 4)
        options = {"ABCD"[i]: str(opts[j]) for i, j in enumerate(order)}
        out.append({
            "id": f"latamqa-cine-{r.article_id}", "question": r.question, "answers": ["ABCD"[order.index(0)]],
            "q_entity": [r.title.replace("_", " ")], "subgraph": [list(t) for t in triples],
            "options": options, "answer_hint": "Reply with only the letter (A, B, C or D) of the correct option.",
        })
        if len(out) == n:
            break
    return out


SLICES = {"BioStrat-QA": slice_biostrat, "HiddenPathQA": slice_hiddenpathqa, "LatamQA-Cine": slice_latamqa}


def load_slices(n=None):
    out = {}
    for name in SLICES:
        rows = [json.loads(l) for l in (OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        out[name] = rows[:n] if n else rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="questions per benchmark")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    download()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in SLICES.items():
        rows = fn(args.n, args.seed)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        sizes = sorted(len(r["subgraph"]) for r in rows)
        print(f"{name}: {len(rows)} questions, triples/question median {sizes[len(sizes) // 2]} "
              f"(min {sizes[0]}, max {sizes[-1]})")


if __name__ == "__main__":
    main()
