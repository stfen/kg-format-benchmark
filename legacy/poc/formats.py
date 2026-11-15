"""Turn the same list of (head, relation, tail) triples into different text formats."""
import json
import re
from collections import defaultdict


def _rel(r):
    """'people.person.place_of_birth' -> 'place of birth', 'directed_by' -> 'directed by'."""
    return r.split(".")[-1].replace("_", " ")


def _group(triples):
    g = defaultdict(lambda: defaultdict(list))
    for h, r, t in triples:
        g[h][_rel(r)].append(t)
    return g


def edge_list(triples):
    return "\n".join(f"({h}, {_rel(r)}, {t})" for h, r, t in triples)


def natural_language(triples):
    return " ".join(f"{h} {_rel(r)} {t}." for h, r, t in triples)


def json_format(triples):
    g = _group(triples)
    data = {h: {r: v[0] if len(v) == 1 else v for r, v in rels.items()} for h, rels in g.items()}
    return json.dumps(data, ensure_ascii=False, indent=1)


def _iri(x):
    return "ex:" + (re.sub(r"\W+", "_", x).strip("_") or "_")


def turtle(triples):
    lines = ["@prefix ex: <http://example.org/> ."]
    for h, rels in _group(triples).items():
        body = " ;\n    ".join(f"{_iri(r)} " + ", ".join(_iri(t) for t in ts) for r, ts in rels.items())
        lines.append(f"{_iri(h)} {body} .")
    return "\n".join(lines)


FORMATS = {
    "edge_list": edge_list,
    "natural_language": natural_language,
    "json": json_format,
    "turtle": turtle,
}
