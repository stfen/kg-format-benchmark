"""Load MetaQA, WebQSP and CWQ and build a small, fixed subgraph for every question.

Each subgraph = triples on the shortest paths from the question entity to the answer
entities ("evidence") + random neighbouring triples ("distractors"), shuffled with a
fixed seed. The same subgraph is reused for every format, so only the format changes.
"""
import random
import re
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
HF = "https://huggingface.co/datasets"
FILES = {
    "metaqa_kb.txt": f"{HF}/camazlucas/MetaQA/resolve/main/kb/kb.txt",
    "metaqa_2hop_test.txt": f"{HF}/camazlucas/MetaQA/resolve/main/2-hop/vanilla/qa_test.txt",
    "webqsp_test.parquet": f"{HF}/rmanluo/RoG-webqsp/resolve/main/data/test-00000-of-00002-9ee8d68f7d951e1f.parquet",
    "cwq_test.parquet": f"{HF}/rmanluo/RoG-cwq/resolve/main/data/test-00000-of-00003-e62a559c5d2b56ca.parquet",
}


def download():
    import requests

    DATA.mkdir(exist_ok=True)
    for name, url in FILES.items():
        path = DATA / name
        if path.exists():
            continue
        print(f"downloading {name} ...")
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)


def build_subgraph(triples, seeds, answers, rng, max_depth=3, max_evidence=20, max_total=40):
    """Return a shuffled list of (h, r, t) or None if no answer is reachable."""
    adj = defaultdict(list)
    for i, (h, _, t) in enumerate(triples):
        adj[h].append(i)
        adj[t].append(i)

    # BFS (undirected) from the seed entities, remembering the triple used to reach each node
    parent = {s: None for s in seeds if s in adj}
    depth = {s: 0 for s in parent}
    queue = deque(parent)
    while queue:
        node = queue.popleft()
        if depth[node] >= max_depth:
            continue
        for i in adj[node]:
            h, _, t = triples[i]
            nxt = t if h == node else h
            if nxt not in parent:
                parent[nxt] = (i, node)
                depth[nxt] = depth[node] + 1
                queue.append(nxt)

    evidence = []
    for a in answers:
        if a not in parent or parent[a] is None:
            continue
        path, node = [], a
        while parent[node] is not None:
            i, node = parent[node]
            path.append(i)
        if len(set(evidence) | set(path)) > max_evidence and evidence:
            break
        evidence.extend(i for i in reversed(path) if i not in evidence)
    if not evidence:
        return None

    nodes = set(seeds)
    for i in evidence:
        nodes.update((triples[i][0], triples[i][2]))
    pool = sorted({i for n in nodes for i in adj.get(n, ()) if i not in evidence})
    n_extra = max(0, max_total - len(evidence))
    chosen = evidence + rng.sample(pool, min(n_extra, len(pool)))
    sub = [tuple(triples[i]) for i in chosen]
    rng.shuffle(sub)
    return sub


def load_metaqa(n, seed=0):
    kb = [tuple(l.split("|")) for l in (DATA / "metaqa_kb.txt").read_text(encoding="utf-8").splitlines() if l.count("|") == 2]
    by_entity = defaultdict(list)
    for i, (h, _, t) in enumerate(kb):
        by_entity[h].append(i)
        by_entity[t].append(i)

    lines = (DATA / "metaqa_2hop_test.txt").read_text(encoding="utf-8").splitlines()
    rng = random.Random(seed)
    rng.shuffle(lines)
    out = []
    for line in lines:
        q, ans = line.split("\t")
        topic = re.search(r"\[(.+?)\]", q).group(1)
        answers = ans.split("|")
        # local 2-hop neighbourhood keeps the BFS cheap
        local = set(by_entity[topic])
        for i in list(local):
            for e in (kb[i][0], kb[i][2]):
                local.update(by_entity[e])
        sub = build_subgraph([kb[i] for i in sorted(local)], [topic], answers, rng, max_depth=2)
        if sub:
            out.append({"id": f"metaqa-{len(out)}", "question": q.replace("[", "").replace("]", ""),
                        "answers": answers, "q_entity": [topic], "subgraph": sub})
        if len(out) == n:
            break
    return out


def load_rog(name, n, seed=0):
    df = pd.read_parquet(DATA / f"{name}_test.parquet").sample(frac=1, random_state=seed)
    rng = random.Random(seed)
    out = []
    for _, r in df.iterrows():
        triples = [tuple(t) for t in r["graph"]]
        a_ent = list(r["a_entity"])
        sub = build_subgraph(triples, list(r["q_entity"]), a_ent, rng)
        if sub:
            out.append({"id": r["id"], "question": r["question"],
                        "answers": sorted(set(r["answer"]) | set(a_ent)),
                        "q_entity": list(r["q_entity"]), "subgraph": sub})
        if len(out) == n:
            break
    return out


def load_all(n, seed=0):
    download()
    return {
        "MetaQA-2hop": load_metaqa(n, seed),
        "WebQSP": load_rog("webqsp", n, seed),
        "CWQ": load_rog("cwq", n, seed),
    }
