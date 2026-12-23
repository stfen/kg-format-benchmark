# kg-format-benchmark

Does the way a knowledge graph is given to an LLM change how well it answers questions?
For every benchmark question we build **one fixed subgraph** and give it to the model under several
**conditions**: no facts at all (`no_kg`, closed-book baseline), or the same triples written as an
edge list, natural-language sentences (templated or naive), JSON or RDF Turtle. Only the representation changes between
conditions, so score differences come from the representation.

This is a rewrite of the proof of concept in `legacy/`; what changed, what was fixed and what is still
open is in [docs/project-migration-from-poc.md](docs/project-migration-from-poc.md). The second phase
(new models with and without reasoning, answer aliases, contamination-free benchmarks, fixes) is
described in [docs/second-phase.md](docs/second-phase.md).

## Prerequisites

| What | Notes |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) | Manages Python and all dependencies. Installs Python 3.13 (from `.python-version`) by itself. |
| git | To clone the repository; run manifests also record the commit you ran. |
| Disk | ~2 GB for the raw benchmark downloads, plus 2–10 GB per model (cached in `~/.cache/huggingface`). |
| Memory | Qwen3.5-0.8B / 2B fit in 16 GB RAM; Gemma 4 E2B (5.1B parameters with its per-layer embeddings) needs ~20 GB in float32, ~10 GB with `dtype: bfloat16`. Models are loaded one at a time. |
| Hardware | An NVIDIA GPU (`cuda`) or an Apple Silicon GPU (`mps`) is used automatically; CPU works but is much slower, especially with thinking on. Current PyTorch CUDA builds no longer support old GPUs such as the GTX 9xx series; those run on the CPU. |
| Hugging Face token | Optional. Without one, downloads work but are rate-limited (`export HF_TOKEN=hf_...`, free at huggingface.co). |
| Internet | For downloads, and once for `kgfb aliases` (Wikidata API). |

Install uv:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                      # macOS / Linux (or: brew install uv)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"           # Windows
```

On Windows, the default `torch` from PyPI runs on the CPU only; for an NVIDIA GPU install the CUDA build
of PyTorch as described on [pytorch.org](https://pytorch.org/get-started/locally/).

## Tutorial

**1. Install.** From the repository root:

```bash
uv sync
uv run kgfb --help        # kgfb is a short alias of kg-format-benchmark
```

**2. Build the question slices.** Downloads the three open-answer benchmarks into `data/raw/` (~2 GB,
mostly the HiddenPathQA graphs, git-ignored) and writes 100 questions per benchmark, each with its evidence
triples and a pool of up to 200 distractor candidates, to `data/slices/<benchmark>.jsonl`. Takes a few minutes the first time; later runs reuse the
downloads. (LatamQA-Cine, multiple choice, is only built when named: `--benchmarks LatamQA-Cine`.)

```bash
uv run kgfb slices
```

**3. Fetch answer aliases.** Looks up every gold answer on Wikidata and saves its other names to
`data/aliases/<benchmark>.json` (small, reviewable, can be committed and corrected by hand). Runs then
report every score twice: strict, and with aliases accepted. Optional; without it both scores are equal.

```bash
uv run kgfb aliases
```

**4. Check that everything works.** One question, Qwen3.5-0.8B, two conditions. The first run
downloads the model (~2 GB).

```bash
uv run kgfb run configs/smoke.yaml
```

The console prints the run folder, e.g. `runs/2026-12-05_1547_smoke_hpqa_1q_qwen0.8b_nokg-json/`,
progress, and Hits@1 per condition when the model is done.

**5. Look at the results.**

```bash
cat runs/<run>/summary.md                                   # Hits@1 grids (strict and with aliases) + all metrics
uv run kgfb show runs/<run> --question hpqa-795             # every reply with its parsed answer and score
uv run kgfb show runs/<run> --question hpqa-795 --prompts   # ... plus the exact prompts
```

**6. Run the pilot.** One question per benchmark × Qwen3.5-0.8B, Qwen3.5-2B, Gemma 4 E2B × 5 text
conditions = 45 generations.

```bash
uv run kgfb run configs/pilot.yaml
```

**7. Reasoning.** `configs/phase3/main_thinking.yaml` runs all five models with thinking on. Thinking
replies can be up to 4096 tokens long, so try a few questions first:

```bash
uv run kgfb run configs/phase3/main_thinking.yaml --limit 5
```

**8. Run the full experiment.** Every slice question × three models with and without thinking × all five
conditions. Try it on a few questions first; `--limit` keeps the config but caps the questions per
benchmark (the run folder name gets `_limit5`).

```bash
uv run kgfb run configs/full.yaml --limit 5
uv run kgfb run configs/full.yaml
```

If a run stops (Ctrl+C, crash, closed laptop), nothing is lost: predictions are saved as they are
produced. Continue it; finished generations are skipped and failed ones retried.

```bash
uv run kgfb run --resume runs/<run>
```

**9. Write your own experiment.** Copy a config and edit it (next section), then
`uv run kgfb run configs/<yours>.yaml`.

## Commands

| Command | What it does |
| --- | --- |
| `uv run kgfb slices [--num-questions 100] [--question-seed 0] [--keep-question-ids] [--benchmarks ...]` | download benchmarks, build `data/slices/*.jsonl` (`--keep-question-ids`: rebuild the questions already in the slice files) |
| `uv run kgfb aliases [--benchmarks ...]` | fetch answer aliases from Wikidata into `data/aliases/*.json` |
| `uv run kgfb verbalization check [--benchmarks ...]` | check the `natural_language` templates in `data/verbalization/*.yaml` against every evidence and distractor-pool triple of the slices (exit code 1 on any problem) |
| `uv run kgfb run CONFIG [--limit N]` | run an experiment into a new run folder |
| `uv run kgfb run CONFIG --run-dir PATH` | start the run in `PATH`, or resume it if `PATH` holds the same config (refuses another) |
| `uv run kgfb run --resume RUN_DIR` | continue an interrupted run |
| `... run [--models KEY ...] [--shard K/N] [--until HH:MM] [--max-hours H]` | session options: only these models (key or alias), only part K of N of the questions, pause before a local time or after H hours (exit code 0) |
| `uv run kgfb status RUN_DIR` | units done per model and benchmark, ETA, locks, the latest session of each station |
| `uv run kgfb merge OUT RUN_DIR ...` | merge copies of one run made on machines without a shared file system (same config and slices only) |
| `uv run kgfb summarize RUN_DIR` | rebuild `summary.csv` / `summary.md` from the predictions |
| `uv run kgfb show RUN_DIR --question ID [--prompts]` | one question across models and conditions |
| `uv run kgfb loops RUN_DIR [--min-repeats 3] [--max-period 256] [--min-span 24]` | replay the loop guard on a run's stored thinking: loops found and tokens saved per condition |
| `uv run kgfb analyze RUN_DIR ... --out DIR [--reference edge_list] [--slices-dir data/slices]` | statistics of one or more run folders as CSV files and `analysis.md` (see [Analysis](#analysis)) |

`summarize`, `show` and `status` take one row per work unit (benchmark, question, variant, model, condition)
and report units generated twice with different replies (e.g. on two stations).

## Night runs

Linux stations with an NVIDIA GPU that share a file system work on **one run folder** together. Each
station runs one model per night (loaded once) and claims it with a lock file (`locks/<model>.lock`, with a
heartbeat; stale after 10 minutes, then another station may take it over). Every session writes only its own
files, so stations never write into the same file. Before each unit a session checks the deadline: it starts
the unit only if 1.5 × its mean time per generation still fits, else it pauses; SIGINT or SIGTERM finish the
current unit and pause, a second signal aborts. The next night resumes where it stopped. Within a model the
work goes round-robin over the benchmarks, question by question, with every variant and condition of a
question together, so a partial night leaves complete paired blocks. A prompt the model already answered
(e.g. `no_kg` under several subgraph seeds) is not generated again; the row gets `reused_from`. At the start
of every session 8 fixed prompts are answered without thinking and compared with the first session's replies
(`canary/`); a difference is logged and kept in the session manifest.

`scripts/night.sh RUN_DIR CONFIG MODEL_KEY...` runs `uv sync --frozen` into a Python environment on the local
disk (`/var/tmp/$USER/kgfb`, or `KGFB_LOCAL`), keeps the Hugging Face cache there too (`HF_HOME`), then runs
`kgfb run CONFIG --run-dir RUN_DIR --models MODEL_KEY... --until 07:30` (or `UNTIL`; with `SHARD=K/N` also `--shard K/N`) and logs to
`RUN_DIR/logs/`. In `crontab -e` on each station, with its own model:

```crontab
# m h  dom mon dow  command
0  20  *   *   *    /shared/kg-format-benchmark/scripts/night.sh /shared/runs/main_thinking configs/phase3/main_thinking.yaml qwen2b-think
30 7   *   *   *    pkill -TERM -f 'bin/kgfb run' || true
```

The second station uses `gemma2b-think`, the third `qwen0.8b-think`, and so on; all use the same run folder
and config. The 07:30 line is a backstop: the session normally pauses before 07:30 by itself, and if a unit
is still running then, it finishes that unit and pauses. Follow the run from any station:

```bash
uv run kgfb status /shared/runs/main_thinking
```

To split one model over several stations, give each `SHARD=K/N scripts/night.sh …` (`--shard K/N` for `kgfb run`; each
shard has its own lock). Keep N the same until the model is finished: shards of different N overlap. The plan of the
phase-3 nights is in [docs/phase3.md](docs/phase3.md). Run folders made on machines without a shared file system are combined with `kgfb merge`.

## Experiments

An experiment is a YAML file in `configs/`. Presets: `smoke.yaml` (sanity check), `pilot.yaml`
(one question per benchmark), `full.yaml` (everything, and every available option), and the phase-3
experiments in `configs/phase3/` ([docs/phase3.md](docs/phase3.md)).

```yaml
name: turtle-vs-json
description: Does Turtle or JSON work better, with and without reasoning?

benchmarks:
  HiddenPathQA: {limit: 50}                          # the first 50 questions of the slice
  ChronoQG:                                          # empty = every question
  BioStrat-QA: {questions: [biostrat-test-3467]}     # or explicit question ids

models:
  - Qwen/Qwen3.5-2B                                  # any Hugging Face Hub chat model
  - {name: Qwen/Qwen3.5-2B, thinking: true}          # the same model with reasoning on
  - {name: google/gemma-4-E4B-it, offload: per_layer_embeddings}  # per-layer embedding table on the CPU
  - name: org/some-new-model
    alias: newmodel                                  # optional short name for the run folder
    released: 2026-05-01                             # required for models not in llm/catalog.py

conditions: [no_kg, json, turtle]                    # or: all

triple_order: as_built                               # or grouped_by_subject (same order for every format)

subgraph:                                            # every question x every combination below
  seeds: [0]                                         # choose the distractors and the triple order
  noise: [fill_to_40]                                # fill_to_40 | r<ratio>, e.g. [r0, r0.5, r1, r2, r4, r8]
  ablation: [none]                                   # none | drop_answer_hop | drop_first_hop | drop_one_random | drop_all_evidence

generation:
  max_new_tokens: 48
  thinking_max_new_tokens: 4096                      # for models with thinking: true
  loop_guard: {enabled: true, min_repeats: 3, max_period: 256, min_span: 24}   # cut looping thinking early
  device: auto                                       # auto | cuda | mps | cpu
  dtype: auto                                        # auto (bfloat16 on CUDA, float16 on MPS, float32 on CPU) | float32 | bfloat16 | float16

output:
  dir: runs
  run_name: "{timestamp}_{name}_{benchmarks}_{questions}q_{models}_{conditions}"
```

Conditions: `no_kg`, `edge_list`, `natural_language_naive`, `natural_language`, `json`, `turtle`. Run-name
placeholders: `timestamp`, `name`, `benchmarks`, `questions`, `models`, `conditions`, `max_new_tokens`,
`device`, `order`. Unknown keys, benchmarks, conditions, question ids or placeholders are rejected
before anything runs, with every problem listed.

**Natural language.** `natural_language` writes each triple as one sentence from a reviewed template for its
relation, in the variant's triple order, joined by spaces. The templates are in
`data/verbalization/<benchmark>.yaml` (config key `verbalization_dir`, default `data/verbalization`), one entry
per relation: `template` with `{head}` and `{tail}`; ChronoQG relations also have `template_time` (with
`{start}` and `{end}`) and `template_point` (with `{time}`). Rendering rules:

- A triple without time uses `template`, one whose start equals its end `template_point`, one with two
  different years `template_time`. A triple with only one of start and end is an error.
- Entity names and years are inserted verbatim. If the name in the last placeholder ends with `.`
  (`Charlton Athletic F.C.`), the template's final period is dropped, so a sentence never ends in `..`.
- BioStrat-QA relations that PrimeKG stores in both directions keep a neutral form ("One of {head} and
  {tail} is a drug indicated for the other."): picking a direction would add information the triple does
  not carry.

There is no fallback wording: a run with `natural_language` is refused before anything is created if a
relation (or the template for a triple's time form) of any evidence or distractor-pool triple of its
questions is missing. `uv run kgfb verbalization check` checks every evidence and distractor-pool triple of
the slices, so every variant: a missing relation or template, a placeholder not inserted exactly once, text
glued onto a name, a template that is not one sentence ending in `.`, or a sentence without a name or year
verbatim is a problem; templates no triple uses are listed as info. `natural_language_naive` is the old
renderer: `head relation tail.` with `_` in the relation written as a space and the time phrase at the end
(`Thomas Reed award received Medal in 1890.`).

Note: prediction files from phase 2 contain the condition `natural_language` produced by the naive
renderer. They are not renamed, so compare them with `natural_language_naive`.

**Subgraph variants.** A slice stores, per question, its `evidence` (the triples that answer it) and a
`distractor_pool` (up to 200 triples that cannot create another correct answer: those touching an
evidence entity first, then a random sample from the benchmark). Every combination of `seeds`, `noise`
and `ablation` in the `subgraph:` section is a *variant*, and every question is asked in every variant
under every model and condition. All formats of a variant show exactly the same triples.

- `seeds`: a seed shuffles the pool (nearby triples stay first) and fixes the triple order (a hash of
  seed, question id and triple). The question sample does not depend on it.
- `noise`: how many distractors are added from the top of the shuffled pool. `fill_to_40` (the main grid)
  adds `40 − |evidence|` (none if the evidence alone has 40 or more triples); `r<ratio>` adds
  `round(ratio × |evidence|)`, so `r0` shows the evidence only. A higher level only adds triples, and the
  triples shared by two levels keep their relative order. When the pool is too small, the variant shows
  the whole pool (10 ChronoQG questions with 26–35 evidence triples cannot reach `r8`).
- `ablation` (applied on top of the noise level): `drop_answer_hop` removes the evidence triples that name
  a gold answer, `drop_first_hop` those that name a topic entity, `drop_one_random` one evidence triple
  chosen by the seed, `drop_all_evidence` all of them (only distractors remain; unlike `no_kg`, which shows
  no facts).

A variant id names the variant in prompts, predictions and summaries: `s{seed}`, plus `.n{ratio}` unless
the noise is `fill_to_40`, plus `.a-{ablation}` unless it is `none`. Examples: `s0` (seed 0, `fill_to_40`),
`s1.n2` (seed 1, `r2`), `s0.n0` (evidence only), `s2.a-drop_answer_hop`. Predictions from before variants
existed are read as variant `v1`. With `triple_order: grouped_by_subject`, the variant's triples are grouped
by subject instead of shown in the hashed order: subjects, and relations within a subject, are ranked by a
hash of seed, question id and name, so triples shared by two noise levels or ablations keep their relative
order there too. JSON and Turtle group by subject themselves (in order of first appearance), so noise and
ablation experiments use `grouped_by_subject`.

**Contamination check.** A model may already know a benchmark that was public before it was trained.
Every benchmark has a release date (its preprint) and every model a release date (`llm/catalog.py`, or
`released:` in the config); a config that pairs a model with a benchmark not released after it is
rejected. Qwen3.5 (2026-03-02) and Gemma 4 (2026-04-02) are older than all three default benchmarks
(July–November 2026).

## Run outputs

Each run writes one folder, named from its timestamp and parameters, e.g.
`runs/2026-12-05_1548_pilot_bio-hpqa-chrono_3q_qwen0.8b-qwen2b-gemma2b_all/`:

| File | Content |
| --- | --- |
| `config.yaml` | the exact config, defaults and `--limit` included |
| `manifest.json` | config hash, slice, alias and template file checksums and question ids, decoding settings (loop guard included), triple order, subgraph variants, pinned chat-template date |
| `sessions/<station>-<session>.json` | one per session: station, pid, options (`--models`, `--shard`, deadline), status (`finished`, `paused`, `locked`, `failed`, `interrupted`) and why, start and stop, units done and reused, git commit and uncommitted changes, package versions, platform, GPU, VRAM, driver, CUDA; per model: Hub revision, device, thinking, token budget, precision, offload, release date, load time, canary result |
| `prompts.jsonl` | the exact prompt of every question × variant × condition |
| `predictions/<station>-<session>.jsonl` | one row per question × variant × model × condition (older runs: one `predictions.jsonl`): reply, thinking (`reasoning`, `reasoning_tokens` kept, `reasoning_tokens_generated`, `thinking_stop`, `loop_period`, `loop_start_token`), what the scorer parsed, gold and accepted aliases, Hits@1 and F1 strict and with aliases, prompt tokens, completion tokens, whether `max_new_tokens` was hit, seconds, device, model revision, question metadata, error; the variant (`variant`, `subgraph_seed`, `noise`, `ablation`), its size (`subgraph_triples`, `evidence_triples`, `distractor_triples`), a checksum of its triples (`subgraph_sha256`) and whether a gold answer or alias is among them (`answer_in_context`); the `station` and `session` that wrote it, and `reused_from` (the unit whose identical prompt it copies the reply of) |
| `summary.csv` | per benchmark × variant × model × condition: n, Hits@1 and F1 (strict and with aliases), tokens, reasoning tokens, seconds, parse-failure rate, truncation rate, thinking forced rate, loop rate and how the thinking ended (`thinking_closed` / `thinking_budget` / `thinking_loop`), errors |
| `summary.md` | the same as readable tables plus Hits@1 grids (models × conditions; strict and with aliases) per benchmark and variant |
| `logs/<station>-<session>.log` | progress and per-generation details with timestamps, full tracebacks of failures |
| `locks/`, `canary/` | which session holds which model; the canary replies of each model's first session |

A model's identity in results is its Hub id, with `+thinking` when reasoning is on
(`Qwen/Qwen3.5-2B+thinking`). A failing generation is recorded with its error and the run continues.
`runs/` is git-ignored; keep a run with `git add -f runs/<run>`. For your own analysis:

```python
from pathlib import Path

from kg_format_benchmark.pipeline import RunDirectory
from kg_format_benchmark.pipeline.summary import predictions_frame

predictions = predictions_frame(RunDirectory(Path("runs/<run>")))  # one row per work unit, every session
predictions.groupby(["model", "condition"])[["hits_at_1", "hits_at_1_alias"]].mean().unstack()
```

## Analysis

`kgfb analyze` recomputes every statistic from the predictions of one or more run folders and the slice files; no
model is loaded. The folders are combined into one row per work unit (failed units left out), so the runs of a grid
can be analysed together. Runs that differ in `triple_order`, decoding settings (backend, batch size, precision,
token budgets, loop guard) or in the slice, alias or template files are refused: these are not part of a work unit's
key, so their rows would replace each other. Units generated twice with different replies are reported.

```bash
uv run kgfb analyze runs/<run-a> runs/<run-b> --out reports/<name> --reference edge_list
```

`--out` gets `analysis.md` (every table, with what it shows) and one CSV per table:

| File | Content |
| --- | --- |
| `cells.csv` | Hits@1 and F1, strict and with aliases, per benchmark x noise x ablation x model x condition: mean over seeds, spread across seeds, 95% CI from a bootstrap over questions |
| `mcnemar.csv` | exact McNemar of every condition against the reference, per seed, with Holm's correction over each benchmark and setting |
| `cochran.csv` | Cochran's Q across the formats (`no_kg` left out), per seed, with Holm's correction |
| `regression.csv` | `hit ~ condition * model + (1 \| question) + (1 \| seed)` per benchmark on the main grid; GEE if the mixed model does not converge (`method` says which) |
| `rank_stability.csv` | Kendall's tau of the model rankings between formats and between seeds (RQ4) |
| `noise_curves.csv` | Hits@1 per noise level `r`, real ratio `distractor_triples / evidence_triples` and capped questions |
| `reply_classes.csv` | share of `gold` / `context_entity` / `outside` / `empty` replies, from the subgraphs rebuilt from the slices |
| `thinking.csv` | loop rate and how thinking ended per format |
| `token_budget.csv` | Hits@1 of each format at the reference's prompt length per noise level (interpolated) |

The reference format (`--reference`, default `edge_list`) is the base of the McNemar tests, the base condition of
the regression and the token budget. Paired tests and the regression use strict Hits@1. The bootstrap resamples
questions (each question's value is its mean over seeds), 2000 resamples with seed 0, so the same runs always give
the same intervals. Runs from before subgraph variants count as one seed (`v1`) and are not reply-classified.

## Benchmarks

Only benchmarks with open answers (entity names) and released after the models are used by default.

| Benchmark | Released | Domain / KG | Question type | Subgraph |
| --- | --- | --- | --- | --- |
| ChronoQG | 2026-07 (arXiv 2607.14770) | temporal facts from CronKG (Wikidata) and EventKG, 1–3 hops | open (entity name), 25 questions per split (Cron/Event × single/multiple time constraints) | support facts with validity years + distractors, 40 triples |
| BioStrat-QA | 2026-08 (arXiv 2608.30556) | medicine, PrimeKG | open (entity names), 1/2/3-hop stratified | reference path + distractors, 40 triples |
| HiddenPathQA | 2026-11-09 (arXiv 2611.11802) | Wikidata, 2–6 hops | open (entity name), converted from 5-option multiple choice ([docs](docs/hiddenpathqa-open-answer.md)) | gold path + distractors, 40 triples |
| LatamQA-Cine | 2026-09 (arXiv 2609.18317) | cinema, KGGen graph from Spanish Wikipedia | multiple choice, 4 options; **off by default** | triples extracted from the source article, 15–60 triples |

Temporal facts (ChronoQG) carry a validity time, which every format writes: a 4th element in the edge
list (`from 1876 to 1878`), the relation's `template_time` or `template_point` sentence (`natural_language`)
or a phrase at the end of the sentence (`natural_language_naive`), `start` / `end` (or `time`) keys in JSON,
a Turtle 1.2 annotation (`{| ex:start "1876" ; ex:end "1878" |}`). Timeless facts render as before.

## Models

| Model | Released | Thinking | Notes |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-0.8B` | 2026-03-02 | yes (off by default) | default |
| `Qwen/Qwen3.5-2B` | 2026-03-02 | yes (off by default) | default |
| `Qwen/Qwen3.5-4B` | 2026-03-02 | yes (off by default) | default; ~9.3 GB in bfloat16 |
| `google/gemma-4-E2B-it` | 2026-04-02 | yes | default; 2.3B effective, 5.1B with per-layer embeddings |
| `google/gemma-4-E4B-it` | 2026-04-02 | yes | default; ~16 GB in bfloat16, 5.6 GB of it the per-layer embedding table: on a 12 GB GPU use `offload: per_layer_embeddings` |
| `google/gemma-4-E4B-it-qat-w4a16-ct` | 2026-06-05 | yes | not a default; Google's 4-bit QAT checkpoint of E4B (11.5 GB, the per-layer table still in bfloat16, so it needs the offload too), only if E4B with offload runs out of memory; a different model (run-folder alias `gemma4b-qat`) |
| Qwen2.5, Llama 3.2, OLMo 2 (legacy defaults) | 2024–2025 | no | still in the catalog |

Release dates are checked against the Hub (repository creation and commit history). With `dtype: auto`
models load in bfloat16 on CUDA, float16 on Apple GPUs and float32 on the CPU; the manifest records the
precision actually used. `offload: per_layer_embeddings` (per model, Gemma 4 only) keeps the per-layer
embedding table (`embed_tokens_per_layer`) on the CPU and the rest on the GPU; only the looked-up rows
cross to the GPU. Image and audio encoders (Gemma 4's `vision_tower`, `audio_tower`) always stay on the
CPU, since prompts are text only. `scripts/check_offload.py` checks on a GPU station that the offloaded
lookup is bit-identical to the same lookup on the GPU for every token id (so the offload cannot change a
reply), then prints peak VRAM and tokens/s on 20 fixed prompts.

Thinking is switched explicitly in the chat template (`enable_thinking`), so models that think by
default are really off when `thinking: false`. Decoding stays greedy in both modes. The thinking text is
stored apart from the answer and only the answer is scored. Thinking models generate in two phases
(budget forcing): the thinking gets at most `generation.thinking_max_new_tokens` tokens (default 4096) and is
then closed for the model, after which the answer gets the same `max_new_tokens` as without thinking. Greedy
thinking often loops, so a loop guard (`generation.loop_guard`) checks every 8 tokens whether the thinking ends
in at least 3 back-to-back copies of one block (at most 256 tokens long, at least 24 tokens in all); if so, the
thinking is cut after the first copy and closed exactly as at the budget. The guard never changes a trace that
does not loop. Every prediction records `thinking_stop` (`closed`, `budget` or `loop`).
`thinking_forced_rate` is the share of replies whose thinking was closed for the model (budget or loop),
`loop_rate` the share cut at a loop; `truncated_rate` the share
whose answer hit the answer budget.

## Layout

```text
src/kg_format_benchmark/
  models/        Triple, Condition, triple ordering, question types, formats (one module per format)
  benchmarks/    one Benchmark per dataset (sources/), distractor sampling, download, JSONL files, slice building
  prompts/       prompt wording (templates.py) and build_prompt(question, condition, order)
  scoring/       normalization, open-answer (with aliases) and multiple-choice scoring
  aliases/       answer aliases from Wikidata and their files
  llm/           LLM backend (Hugging Face transformers), model catalog, reasoning split, budget forcing, loop guard, devices
  pipeline/      run configs, runner, run folders (records, manifest, logs), summaries
  analysis/      statistics of finished runs (kgfb analyze): CIs, paired tests, regression, ranks, noise, replies
  cli/           command-line arguments (parser.py) and what each command does (commands.py)
  main.py        entry point: parse the command line, call the command's handler
configs/         experiment presets: smoke, pilot, full; phase3/ holds the phase-3 experiments
docs/            project notes: migration from the proof of concept, second phase, HiddenPathQA conversion
legacy/          the proof of concept (reference only)
```

## Development

```bash
uv run pytest                 # tests; no model or data download needed
uv run ruff check src tests   # lint (rules in pyproject.toml)
uv run ruff format src tests  # format
uv run pyright                # type check (standard mode, as Pylance)
uv add <package>              # add a dependency (uv add --dev <package> for tools)
```

The KG embedding condition (soft prompts from TransE vectors) and its training command were removed in
phase 3; see [docs/second-phase.md](docs/second-phase.md).
