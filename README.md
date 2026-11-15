# kg-format-benchmark

Does the way a knowledge graph is written into a prompt change how well an LLM answers questions?
For every benchmark question we build **one fixed subgraph** and give it to the model under several
**conditions**: no facts at all (`no_kg`, closed-book baseline) or the same triples written as an
edge list, natural-language sentences, JSON or RDF Turtle. Only the serialization changes between
conditions, so score differences come from the format.

This is a clean rewrite of the proof of concept in `legacy/` (see `legacy/pipeline/main.py`).

## Usage

```bash
uv run kg-format-benchmark slices                      # download benchmarks, build data/slices/*.jsonl
uv run kg-format-benchmark slices --num-questions 50 --seed 1 --benchmarks HiddenPathQA
uv run pytest
```

Raw downloads go to `data/raw/` (git-ignored, ~2 GB, mostly the HiddenPathQA graphs); slices go to
`data/slices/<benchmark>.jsonl`.

## Layout

```text
src/kg_format_benchmark/
  models/        Triple, Condition, question types, formats (one module per format)
  benchmarks/    one Benchmark per dataset (sources/), distractor sampling, download, JSONL files
  prompts/       prompt wording (templates.py) and build_prompt(question, condition)
  scoring/       normalization, open-answer and multiple-choice scoring
  main.py        CLI
```

## Benchmarks

| Benchmark | Domain / KG | Question type | Subgraph |
| --- | --- | --- | --- |
| BioStrat-QA | medicine, PrimeKG | open (entity names), 1/2/3-hop stratified | reference path + distractors, 40 triples |
| HiddenPathQA | Wikidata, 2–6 hops | multiple choice, 5 options | gold path + distractors, 40 triples |
| LatamQA-Cine | cinema, KGGen graph from Spanish Wikipedia | multiple choice, 4 options | triples extracted from the source article, 15–60 triples |

## Known issues and differences from legacy

Status of every quirk found while porting `legacy/`. Each was checked against the legacy outputs:
slices are identical for all 300 questions, prompts for all 1500 (question × condition), and scores for
all 45 saved pipeline predictions.

### Fixed

| Issue | Type | In legacy | Effect |
| --- | --- | --- | --- |
| Replies that copy the Turtle prefix (`ex:Comedy`) never matched the gold answer (`Comedy`) | bug | yes | Penalized Turtle for a scoring reason, not a reading one. On legacy PoC predictions, 6 Turtle replies are rescued; Turtle Hits@1 rises 0.80 → 0.82 (MetaQA) and 0.73 → 0.76 (WebQSP), so the Turtle numbers in `legacy/poc/README.md` are slightly too low. `normalize` now drops a leading `ex:`. |
| A reply starting with the article "A" (`"A protein that…"`) counted as choosing option A | bug | yes | A leading letter now only counts if no lowercase word follows it. No effect on the saved replies. |
| A reply that is an option's text without its letter (`"Marie Pasteur"`) scored 0 | improvement | yes | Falls back to an exact (normalized) match with one option's text, so a format that makes models echo text instead of letters is not marked wrong. No effect on the saved replies. |
| Distractor blocking kept `(head, relation)` and `(relation, tail)` pairs in one set, so a triple could be blocked when an entity name equals a relation name | latent bug | yes | Two separate sets now. No effect on the current slices. |
| Multiple-choice options were spliced into the prompt by replacing the first `"\nReply"`, which would land inside the facts if a fact line started with "Reply" | latent bug | yes | Prompts are now built from parts. Never triggered (all prompts identical). |
| HiddenPathQA `q_entity` was a string, the other benchmarks a list | inconsistency | yes | Always a tuple (`q_entities`). |
| LatamQA files moved from Git LFS to normal git storage; the legacy `media.githubusercontent.com` URLs return 404 | external change | – | Downloads use `raw.githubusercontent.com`; same commit, identical slices. |

### Changed on purpose

- Slice files use a new schema: `kind` (`open` / `multiple_choice`), `text`, `q_entities`, `answers`
  (open) or `options` + `answer` (multiple choice), `meta`. Legacy rows are not read directly.
- The multiple-choice answer instruction ("Reply with only the letter (A, B, C or D)…") is derived from
  the options instead of being stored per question (`answer_hint`).
- The answer separator `|` is one constant (`prompts/templates.py`) shared by the prompt and the scorer.

### Known, not fixed

| Issue | Type | In legacy | Why it is not fixed / what is needed |
| --- | --- | --- | --- |
| `relation_label` keeps only the text after the last `.` (meant for Freebase ids like `people.person.place_of_birth`), which also cuts free-text relations: `"consideró a Mil nubes de paz... como un"` → `" como un"` | bug | yes | Affects 4 of 5293 LatamQA triples in every format. Fixing it changes format output vs legacy. **Recommended**: only split ids that look like `word.word.word`. |
| Turtle turns names into IRIs by replacing non-word characters with `_`, so distinct names can collide (`Hooker's` and `Hooker s` → `ex:Hooker_s`) | bug | yes | 2 collisions across the 300 questions (HiddenPathQA, LatamQA). Needs a collision-free IRI scheme. |
| JSON and Turtle group triples by subject, so they change the **order** of facts as well as the format | confound | yes | Kept for parity. **Needed**: make grouping optional, or apply the same ordering to every format, before claiming a pure format effect. |
| The `natural_language` format is a naive `subject relation object.` template | limitation | yes | A real verbalizer (LLM or KG-to-text) is a separate condition, with its own quality as a variable. |
| Open answers separated by commas instead of `\|` (`"Syria, Algeria, …"`) are read as one answer | edge case | yes | Splitting on commas would break names like `Washington, D.C.`. |
| Lowercase option letters (`b)`) are only recognised after "answer is" | edge case | yes | Not seen in real replies; a lowercase `a` is ambiguous with the article. |
| No answer aliases (`NYC` vs `New York City`) | limitation | parameter existed, never filled | The benchmarks ship no alias lists. |
| No partial matching (gold answer contained in the reply, as in RoG's evaluation) | design choice | no | Gives false positives (`black comedy` contains `comedy`). |
| Subgraphs are "oracle": the evidence is always included | design | yes | Results measure how well a model reads a format, not retrieval quality. |
| LatamQA-Cine has no distractors and a different size cap (60, by word overlap with question and options); its subgraphs range from 15 to 60 triples | design | yes | Prompt length is not comparable across benchmarks, only across formats within one. |
| BioStrat-QA stratification gives the remainder to the lowest hop counts and assumes hop counts are numbered from 1 | edge case | yes | True for the current data. |
| Evidence is never cut, even if it exceeds the 40-triple cap | edge case | yes | Never happens in the current slices (all exactly 40). |
| Benchmark labels are not audited | limitation | yes | Audits of popular KGQA datasets found substantial label noise; not checked for these three. |

### Future work

- Fix `relation_label` and Turtle IRI collisions (both change format output, so do it as a deliberate, documented change).
- Separate the ordering effect from the format effect (see grouping above).
- Subgraph construction as an experiment setting (size, noise, equal token budget) instead of per-benchmark code.
- More formats (YAML, JSON-LD, tables, paths, LLM verbalization) and more models.
- Statistics over results (McNemar / bootstrap CIs) instead of raw differences of a few points.
