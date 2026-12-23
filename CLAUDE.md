# CLAUDE.md

Guidance for working in this repository.

## Research topic

> Investigate how different ways of presenting Knowledge Graph data to LLMs (e.g. triples, textual
> descriptions, structured formats, KG embeddings) affect their performance on existing benchmarks.
> Analyze how these differences may influence the evaluation and comparison of KG-LLM methods.

The project has two layers:

1. **Measurement** – how much does the *serialization* of the same KG facts change LLM accuracy?
2. **Consequences** – do these differences distort published comparisons/rankings of KG-LLM methods
   (most papers treat serialization as a neutral, often unreported, implementation detail)?

Proposed research questions (from the exploration phase, `legacy/reports/summary.html`):

- **RQ1** Size of the format effect on KGQA with a fixed subgraph; is it consistent across models/sizes?
- **RQ2** How do entity naming, triple order, subgraph size and noise interact with format?
- **RQ3** With an equal training budget, does a KG-embedding prefix beat fine-tuned text? (Out of
  scope since phase 3, which removed the KG embedding condition.)
- **RQ4** Do published method rankings survive when formats are swapped?
- **RQ5** (optional) Does the effect differ for head vs tail entities / memorized vs unseen facts?

## Core experimental principle (do not break this)

**Freeze everything except the representation.** For each question exactly one subgraph is built
once (fixed seed) and cached; every format, model and condition reads *that same list of triples*.
Only the serializer changes. Consequences for the code:

- Subgraph construction (retrieval) and serialization are separate stages with a cached artifact
  between them. Never rebuild/resample a subgraph per format or per model.
- The prompt template, decoding settings (greedy, fixed `max_new_tokens`), answer instructions and
  scoring must be identical across conditions; only the `{context}` block and its format name differ.
- Every source of randomness takes an explicit seed (question sampling, distractor sampling, shuffling).
- Always include the **`no_kg`** closed-book baseline (no facts given) next to the formats.
- Subgraphs are "oracle" (they always contain the answer path), so results measure *how well the
  model reads a format*, not retrieval quality. Keep that framing in reports.
- Record prompt token counts: formats differ a lot in cost, and comparisons should be possible at
  both **equal facts** and **equal token budget**.

## Domain vocabulary

- **Triple** `(head, relation, tail)` / `(subject, predicate, object)`; **KG** = set of triples.
- **Subgraph / slice** – the triples given to the LLM for one question = **evidence** (triples on the
  path from the question entity `q_entity` to the answer) + **distractors** (neighbouring/random
  triples), capped at ~40 and shuffled.
- **Distractor safety** – a distractor must not share `(head, relation)` or `(relation, tail)` with an
  evidence triple, otherwise it may introduce an alternative correct answer.
- **Multi-hop** – answering needs a chain of ≥2 triples (e.g. writer → film → genre).
- **Formats / serializations** (implemented): `edge_list`, `natural_language` (reviewed per-relation
  templates, `data/verbalization/`), `natural_language_naive` (the old `head relation tail.` template,
  = phase 2's `natural_language`), `json` (grouped by subject), `turtle` (RDF, `ex:` IRIs). Candidates from the literature:
  YAML, JSON-LD, N-Triples, CSV/Markdown tables, adjacency lists, Cypher, paths
  (`A -r1-> B -r2-> C`), LLM/KG-to-text verbalization, graph images, KG embeddings / soft prompts
  (white-box models + training only). A KG embedding condition (TransE vectors through a trained
  per-model encoder, spliced in as soft tokens) was built in phase 2 and removed in phase 3.
- **Within-format factors**: entity naming (labels vs IDs vs pseudonyms), ordering/grouping, noise,
  subgraph size. Grouping by subject (JSON/Turtle) also changes triple order – a confound; the run
  setting `triple_order: grouped_by_subject` gives every format the same grouped order.
- **Metrics**: Hits@1 (first predicted answer is gold), answer-set F1, EM; for multiple choice the
  option letter is compared. Normalization: lowercase, punctuation and `_` → space, drop articles
  (so Turtle IRIs like `Hooker_s` match `Hooker's`).
- **Statistics** (planned): McNemar / Cochran's Q, bootstrap CIs, Holm correction, mixed-effects
  regression. With n=100 per benchmark, gaps of a few points are noise.

## Benchmarks

Prefer benchmarks that ship pre-extracted subgraphs (no live SPARQL endpoint → no retrieval variance).

| Name | Domain / KG | Source | Answer type |
|---|---|---|---|
| MetaQA 1/2/3-hop | movies KB | HF `camazlucas/MetaQA` | entity list; topic entity in `[brackets]` |
| WebQSP (RoG) | Freebase | HF `rmanluo/RoG-webqsp` (`graph` field) | entity list |
| CWQ (RoG) | Freebase | HF `rmanluo/RoG-cwq` | entity list |
| BioStrat-QA | medicine, PrimeKG | HF `kjh-0906/biostrat-qa` | entity list, 1/2/3-hop stratified |
| HiddenPathQA | Wikidata, 2–6 hops | HF `suminJo/HiddenPathQA` (2 GB graphs file) | entity (open; converted from 5-option MC, see `docs/hiddenpathqa-open-answer.md`) |
| LatamQA-Cine | KGGen graph from Spanish Wikipedia | GitHub `Payblito/KG_RAG-vs-Textual_RAG_LATAM_MCQ` | 4-option MC, Spanish; **disabled by default** |
| ChronoQG | temporal facts, CronKG (Wikidata) + EventKG, 1–3 hops | anonymous repo `ChronoQG-AB85` (arXiv 2607.14770) | entity (open); facts carry validity years |

Not for the first pass: GrailQA, QALD, LC-QuAD (need live endpoints). Caveat: audits report ~57%
label correctness on popular KGQA datasets.

Second-phase rules (see `docs/second-phase.md`):

- **No contamination:** a benchmark may only be paired with models released before it. Benchmarks
  carry `released` dates, models are in `llm/catalog.py` (or `released:` in the config); the config
  validator enforces this. Active set: ChronoQG (2026-07), BioStrat-QA (2026-08), HiddenPathQA (2026-11).
- **Open answers only:** no multiple-choice (ABCD) benchmarks in experiments; LatamQA-Cine stays in
  the code but is not built or run unless named.
- **Answer aliases** from Wikidata (`data/aliases/*.json`, separate from slices) give a second score
  (`hits_at_1_alias`, `f1_alias`) next to the strict one; never replace the strict score.

## Models

Small open-weight instruct models run locally via HF `transformers`. Defaults: `Qwen/Qwen3.5-0.8B`,
`Qwen/Qwen3.5-2B`, `google/gemma-4-E2B-it`, each with thinking off and on (`thinking: true` in the
config, `enable_thinking` in the chat template; the reasoning is stored apart and only the answer is
scored). Legacy defaults (`Qwen/Qwen2.5-1.5B-Instruct`, `unsloth/Llama-3.2-1B-Instruct`,
`allenai/OLMo-2-0425-1B-Instruct`) remain in the catalog.
Load one model at a time and free memory between models. Some chat templates reject a system role –
fall back to prepending it to the user message. Free APIs are a secondary, black-box-only option.

## Repository layout

```
src/kg_format_benchmark/   new implementation (uv project, Python 3.13); see README.md for layout and usage
configs/                   experiment presets (YAML): smoke, pilot, full; phase3/ = the phase-3 experiments (docs/phase3.md) – run with `uv run kgfb run <config>`
runs/                      run folders (git-ignored): config, manifest, prompts, predictions, summaries, log
legacy/                    proof-of-concept code and exploration-phase outputs (reference only)
  prompt.md                original research brief for the exploration phase
  p3.txt                   text scrape of arXiv 2510.20345 (seed paper)
  poc/                     PoC experiment
    data.py                MetaQA/WebQSP/CWQ download + BFS evidence subgraph + random distractors
    slices.py              2026 benchmarks (BioStrat, HiddenPathQA, LatamQA) -> data/slices/*.jsonl
    formats.py             triples -> edge_list / natural_language / json / turtle
    run.py                 prompts, generation, scoring, summary.csv + report.html
    data/, results/        downloaded data, cached slices, PoC results (n=100, Qwen2.5-1.5B)
  pipeline/main.py         one question × 3 models × all formats (imports poc/ via sys.path)
  reports/                 HTML research reports (EN + pl/), raw-notes/*.md literature notes
```

`legacy/` is **read-only reference**: don't modify or import from it in the new code. Port ideas,
not code. The literature context (papers, numbers, taxonomy, protocol) lives in
`legacy/reports/raw-notes/` and `legacy/reports/summary.html` – check there before re-researching.

### Shared question schema (legacy, worth keeping)

```json
{"id": "...", "question": "...", "answers": ["..."], "q_entity": ["..."],
 "subgraph": [["h", "r", "t"], ...],
 "options": {"A": "...", ...},      // optional: multiple choice; answers then hold letters
 "answer_hint": "...",              // optional: expected answer form
 "num_hops": 2, ...}                // optional benchmark-specific metadata
```

### Known legacy issues to clean up in the new implementation

- Two different subgraph builders (`data.build_subgraph` without distractor safety vs
  `slices.add_distractors` with it); should be one function.
- `pipeline/` imports `poc/` through `sys.path` hacks; `run.py` mutates a global `OUT`.
- Prompt answer-hint is swapped in via string `replace` on the rendered prompt; MC options inserted
  the same way.
- `q_entity` is sometimes a string (HiddenPathQA) instead of a list.
- Device selection assumes CUDA or CPU only (no Apple `mps`); legacy run docs are for Windows.
- `.gitignore` still points at `poc/data/...` paths from before the move into `legacy/`.
- No tests, no caching of model outputs, no experiment tracking.

## Working conventions

- Code style: no single-letter variable names (also in comprehensions, loops and tests – use
  `head, relation, tail`, `question`, `match`, …); every class, function and method gets a
  docstring saying what it does.
- Environment and dependencies via **uv** (`uv add <pkg>`, `uv run ...`); entry point
  `kg-format-benchmark` → `kg_format_benchmark:main`.
- Lint and types: `uv run ruff check src tests`, `uv run ruff format src tests` and `uv run pyright`
  (standard mode, as Pylance) stay clean; the rules are in `pyproject.toml`.
- Large datasets are downloaded on demand into a git-ignored data directory, never committed.
  Small derived artifacts (cached slices, summaries) may be committed for reproducibility.
- Keep formats as small pure functions `list[Triple] -> str` registered by name, so adding a format
  is a one-function change. Keep scoring a pure function with unit tests.
- Write per-prediction records (JSONL: benchmark, format, model, id, prompt tokens, prediction,
  scores) so any table can be recomputed without re-running models.
- Report results with n, model, seed and decoding settings; don't claim a winner from a few points.
