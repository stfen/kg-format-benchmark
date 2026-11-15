# kg-format-benchmark

Does the way a knowledge graph is written into a prompt change how well an LLM answers questions?
For every benchmark question we build **one fixed subgraph** and give it to the model under several
**conditions**: no facts at all (`no_kg`, closed-book baseline) or the same triples written as an
edge list, natural-language sentences, JSON or RDF Turtle. Only the serialization changes between
conditions, so score differences come from the format.

This is a clean rewrite of the proof of concept in `legacy/` (see `legacy/pipeline/main.py`).

## Usage

`kgfb` is a short alias of `kg-format-benchmark`.

```bash
uv sync                                     # install dependencies
uv run kgfb slices                          # download benchmarks, build data/slices/*.jsonl
uv run kgfb run configs/smoke.yaml          # 1 question x 1 small model: checks that everything works
uv run kgfb run configs/pilot.yaml          # the legacy pipeline setup: 3 questions x 3 models x all conditions
uv run kgfb run configs/full.yaml --limit 5 # any config as a quick trial (run name gets _limit5)
uv run kgfb run --resume runs/<run>         # continue an interrupted run (failed generations are retried)
uv run kgfb summarize runs/<run>            # rebuild summary.csv / summary.md from predictions.jsonl
uv run kgfb show runs/<run> --question hpqa-790 [--prompts]   # one question across models and conditions
uv run pytest
```

Raw downloads go to `data/raw/` (git-ignored, ~2 GB, mostly the HiddenPathQA graphs); slices go to
`data/slices/<benchmark>.jsonl`.

### Experiments

An experiment is a YAML file in `configs/` (see `configs/full.yaml` for every option):

```yaml
name: pilot
benchmarks:
  BioStrat-QA:  {questions: [biostrat-test-3467]}   # explicit ids, {limit: N}, or empty = all
  HiddenPathQA: {limit: 1}
models: [Qwen/Qwen2.5-1.5B-Instruct, unsloth/Llama-3.2-1B-Instruct]
conditions: all                                      # or e.g. [no_kg, json]
generation: {max_new_tokens: 48, device: auto}       # auto | cuda | mps | cpu
output: {dir: runs, run_name: "{timestamp}_{name}_{benchmarks}_{questions}q_{models}_{conditions}"}
```

Unknown keys, benchmarks, conditions or name placeholders are rejected with every problem listed.
Each run writes a folder named from the timestamp and its parameters, e.g.
`runs/2026-11-15_1602_pilot_bio-hpqa-latam_3q_qwen1.5b-llama1b-olmo1b_all/` (git-ignored; commit runs
worth keeping with `git add -f`):

| File | Content |
| --- | --- |
| `config.yaml` | the exact config, defaults and `--limit` included |
| `manifest.json` | status, start/end/resume times, git commit and uncommitted changes, package versions, platform, device, model Hub revisions, slice checksums and question ids, decoding settings, pinned chat-template date |
| `prompts.jsonl` | the exact prompt of every question × condition |
| `predictions.jsonl` | one row per question × model × condition: reply, what the scorer parsed from it, gold, Hits@1, F1, prompt/completion tokens, whether `max_new_tokens` was hit, seconds, device, question metadata, error |
| `summary.csv` | per benchmark × model × condition: n, Hits@1, F1, tokens, seconds, parse-failure rate, truncation rate, errors |
| `summary.md` | the same as readable tables plus a Hits@1 grid (models × conditions) per benchmark |
| `run.log` | progress and per-generation details with timestamps, full tracebacks of failures |

Predictions are appended as they are produced, so an interrupted run loses nothing; a failing
generation is recorded with its error and the run continues.

## Layout

```text
src/kg_format_benchmark/
  models/        Triple, Condition, question types, formats (one module per format)
  benchmarks/    one Benchmark per dataset (sources/), distractor sampling, download, JSONL files
  prompts/       prompt wording (templates.py) and build_prompt(question, condition)
  scoring/       normalization, open-answer and multiple-choice scoring
  llm/           LLM backends (Hugging Face transformers), device selection
  pipeline/      run configs, runner, run folders (records, manifest, logs), summaries
  main.py        CLI
configs/         experiment presets: smoke, pilot, full
```

## Benchmarks

| Benchmark | Domain / KG | Question type | Subgraph |
| --- | --- | --- | --- |
| BioStrat-QA | medicine, PrimeKG | open (entity names), 1/2/3-hop stratified | reference path + distractors, 40 triples |
| HiddenPathQA | Wikidata, 2–6 hops | multiple choice, 5 options | gold path + distractors, 40 triples |
| LatamQA-Cine | cinema, KGGen graph from Spanish Wikipedia | multiple choice, 4 options | triples extracted from the source article, 15–60 triples |

## Known issues and differences from legacy

Status of every quirk found while porting `legacy/`. Each was checked against the legacy outputs:
slices are identical for all 300 questions, prompts for all 1500 (question × condition), scores for
all 45 saved pipeline predictions, and model replies for 39 of those 45 (all differences come from the
Llama date, see below).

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
| Llama 3.x chat templates write `Today Date: <day of the run>` into the system message, so the same experiment gave different Llama replies on different days | reproducibility bug | yes | All 6 replies (of 45) that differ from the saved legacy pipeline run are Llama's; Qwen and OLMo reproduce legacy exactly, and prompt token counts match for all 45. Setting the date to 6 or 11 Nov 2026 reproduces all 15 legacy Llama replies (45/45 overall, on Apple `mps`), so the date was the only cause. The date is now pinned (`CHAT_TEMPLATE_DATE`, the template's own fallback `26 Jul 2024`); templates without a date ignore it. Llama replies therefore no longer match the legacy run, which used its own run date. |
| The chat-template fallback (system text folded into the user message) caught **any** exception, so a real error was silently retried as a different prompt | bug | yes | Only the template's own error (`jinja2.TemplateError`) triggers the fallback. |
| `pad_token_id or eos_token_id` replaced a valid pad id `0` with the EOS id | latent bug | yes | Falls back to EOS only when the pad id is missing. |
| Device was CUDA or CPU only | limitation | yes | Apple GPUs (`mps`) are used in float16. |
| Greedy decoding left the model's sampling defaults (temperature, top-p) set, which `transformers` warns about | cosmetic | yes | They are unset explicitly; greedy output is unchanged. |
| A model was only freed after all its generations succeeded | robustness | yes | Models are used in a `with` block that frees memory on errors too. |
| No per-generation records beyond the reply and scores, no run metadata, no resume; one crash lost the run | limitation | yes | Run folders with a manifest, prompts, rich prediction rows (appended as produced), summaries and a log; `--resume` continues and retries failed generations. |
| Model versions were not recorded, so a model updated on the Hub could silently change results | reproducibility | yes | The Hub commit of every model is stored in the manifest and in each prediction. |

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
| Greedy replies can differ between hardware/precision (legacy: NVIDIA GPU; now also Apple `mps` and CPU float32) | reproducibility | yes | Qwen and OLMo reproduced the legacy CUDA replies exactly on `mps`, but this is not guaranteed; record the device with every run. |
| Prompts are generated one at a time | performance | yes | Batching is faster, but padding can change greedy outputs slightly. |
| Prompt token counts include the model's chat template, so they differ between models | design | yes | Compare token counts between formats within one model. |

### Future work

- Fix `relation_label` and Turtle IRI collisions (both change format output, so do it as a deliberate, documented change).
- Separate the ordering effect from the format effect (see grouping above).
- Subgraph construction as an experiment setting (size, noise, equal token budget) instead of per-benchmark code.
- More formats (YAML, JSON-LD, tables, paths, LLM verbalization) and more models.
- Statistics over results (McNemar / bootstrap CIs) instead of raw differences of a few points.
