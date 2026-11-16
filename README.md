# kg-format-benchmark

Does the way a knowledge graph is written into a prompt change how well an LLM answers questions?
For every benchmark question we build **one fixed subgraph** and give it to the model under several
**conditions**: no facts at all (`no_kg`, closed-book baseline) or the same triples written as an
edge list, natural-language sentences, JSON or RDF Turtle. Only the serialization changes between
conditions, so score differences come from the format.

This is a rewrite of the proof of concept in `legacy/`; what changed, what was fixed and what is still
open is in [docs/project-migration-from-poc.md](docs/project-migration-from-poc.md).

## Prerequisites

| What | Notes |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) | Manages Python and all dependencies. Installs Python 3.13 (from `.python-version`) by itself. |
| git | To clone the repository; run manifests also record the commit you ran. |
| Disk | ~2 GB for the raw benchmark downloads, plus 1–3 GB per model (the three default models ~9 GB, cached in `~/.cache/huggingface`). |
| Memory | 16 GB RAM is comfortable for the default 0.5–1.5B models; models are loaded one at a time. |
| Hardware | An NVIDIA GPU (`cuda`) or an Apple Silicon GPU (`mps`) is used automatically; CPU works but is much slower. |
| Hugging Face token | Optional. Without one, downloads work but are rate-limited (`export HF_TOKEN=hf_...`, free at huggingface.co). |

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

**2. Build the question slices.** Downloads the four benchmarks into `data/raw/` (~2 GB, mostly the
HiddenPathQA graphs, git-ignored) and writes 100 questions per benchmark, each with its fixed subgraph,
to `data/slices/<benchmark>.jsonl`. Takes a few minutes the first time; later runs reuse the downloads.

```bash
uv run kgfb slices
```

**3. Check that everything works.** One question, one small model, two conditions. The first run
downloads Qwen2.5-0.5B (~1 GB), then takes about 30 seconds.

```bash
uv run kgfb run configs/smoke.yaml
```

The console prints the run folder, e.g. `runs/2026-11-15_1547_smoke_hpqa_1q_qwen0.5b_nokg-json/`,
progress, and Hits@1 per condition when the model is done.

**4. Look at the results.**

```bash
cat runs/<run>/summary.md                                   # Hits@1 grid + all metrics
uv run kgfb show runs/<run> --question hpqa-795             # every reply with its parsed answer and score
uv run kgfb show runs/<run> --question hpqa-795 --prompts   # ... plus the exact prompts
```

**5. Run the pilot.** The legacy pipeline setup: 3 questions × 3 models × 5 conditions = 45
generations. About 3 minutes plus ~9 GB of model downloads the first time.

```bash
uv run kgfb run configs/pilot.yaml
```

**6. Run the full experiment.** All 400 questions × 3 models × 5 conditions = 6000 generations, a few
hours on a laptop GPU. Try it on a few questions first; `--limit` keeps the config but caps the
questions per benchmark (the run folder name gets `_limit5`).

```bash
uv run kgfb run configs/full.yaml --limit 5
uv run kgfb run configs/full.yaml
```

If a run stops (Ctrl+C, crash, closed laptop), nothing is lost: predictions are saved as they are
produced. Continue it; finished generations are skipped and failed ones retried.

```bash
uv run kgfb run --resume runs/<run>
```

**7. Write your own experiment.** Copy a config and edit it (next section), then
`uv run kgfb run configs/<yours>.yaml`.

## Commands

| Command | What it does |
| --- | --- |
| `uv run kgfb slices [--num-questions 100] [--seed 0] [--benchmarks ...]` | download benchmarks, build `data/slices/*.jsonl` |
| `uv run kgfb run CONFIG [--limit N]` | run an experiment into a new run folder |
| `uv run kgfb run --resume RUN_DIR` | continue an interrupted run |
| `uv run kgfb summarize RUN_DIR` | rebuild `summary.csv` / `summary.md` from `predictions.jsonl` |
| `uv run kgfb show RUN_DIR --question ID [--prompts]` | one question across models and conditions |

## Experiments

An experiment is a YAML file in `configs/`. Presets: `smoke.yaml` (sanity check), `pilot.yaml`
(legacy setup), `full.yaml` (everything, and every available option).

```yaml
name: turtle-vs-json
description: Does Turtle or JSON work better for multiple choice?

benchmarks:
  HiddenPathQA: {limit: 50}                          # the first 50 questions of the slice
  LatamQA-Cine:                                      # empty = every question
  BioStrat-QA: {questions: [biostrat-test-3467]}     # or explicit question ids

models:
  - Qwen/Qwen2.5-1.5B-Instruct                       # any Hugging Face Hub chat model
  - name: Qwen/Qwen2.5-3B-Instruct
    alias: qwen3b                                    # optional short name for the run folder

conditions: [no_kg, json, turtle]                    # or: all

generation:
  max_new_tokens: 48
  device: auto                                       # auto | cuda | mps | cpu

output:
  dir: runs
  run_name: "{timestamp}_{name}_{benchmarks}_{questions}q_{models}_{conditions}"
```

Conditions: `no_kg`, `edge_list`, `natural_language`, `json`, `turtle`. Run-name placeholders:
`timestamp`, `name`, `benchmarks`, `questions`, `models`, `conditions`, `max_new_tokens`, `device`.
Unknown keys, benchmarks, conditions, question ids or placeholders are rejected before anything runs,
with every problem listed.

## Run outputs

Each run writes one folder, named from its timestamp and parameters, e.g.
`runs/2026-11-15_1548_pilot_bio-hpqa-latam_3q_qwen1.5b-llama1b-olmo1b_all/`:

| File | Content |
| --- | --- |
| `config.yaml` | the exact config, defaults and `--limit` included |
| `manifest.json` | status, start/end/resume times, git commit and uncommitted changes, package versions, platform, device, model Hub revisions, slice checksums and question ids, decoding settings, pinned chat-template date |
| `prompts.jsonl` | the exact prompt of every question × condition |
| `predictions.jsonl` | one row per question × model × condition: reply, what the scorer parsed from it, gold, Hits@1, F1, prompt/completion tokens, whether `max_new_tokens` was hit, seconds, device, model revision, question metadata, error |
| `summary.csv` | per benchmark × model × condition: n, Hits@1, F1, tokens, seconds, parse-failure rate, truncation rate, errors |
| `summary.md` | the same as readable tables plus a Hits@1 grid (models × conditions) per benchmark |
| `run.log` | progress and per-generation details with timestamps, full tracebacks of failures |

A failing generation is recorded with its error and the run continues. `runs/` is git-ignored; keep a
run with `git add -f runs/<run>`. For your own analysis:

```python
import pandas as pd

predictions = pd.read_json("runs/<run>/predictions.jsonl", lines=True)
predictions.groupby(["model", "condition"])["hits_at_1"].mean().unstack()
```

## Benchmarks

| Benchmark | Domain / KG | Question type | Subgraph |
| --- | --- | --- | --- |
| BioStrat-QA | medicine, PrimeKG | open (entity names), 1/2/3-hop stratified | reference path + distractors, 40 triples |
| HiddenPathQA | Wikidata, 2–6 hops | open (entity name), converted from 5-option multiple choice ([docs](docs/hiddenpathqa-open-answer.md)) | gold path + distractors, 40 triples |
| LatamQA-Cine | cinema, KGGen graph from Spanish Wikipedia | multiple choice, 4 options | triples extracted from the source article, 15–60 triples |
| ChronoQG | temporal facts from CronKG (Wikidata) and EventKG, 1–3 hops | open (entity name), 25 questions per split (Cron/Event × single/multiple time constraints) | support facts with validity years + distractors, 40 triples |

Temporal facts (ChronoQG) carry a validity time, which every format writes: a 4th element in the edge
list (`from 1876 to 1878`), a phrase at the end of the sentence, `start` / `end` (or `time`) keys in JSON,
and a Turtle 1.2 annotation (`{| ex:start "1876" ; ex:end "1878" |}`). Timeless facts render as before.

## Layout

```text
src/kg_format_benchmark/
  models/        Triple, Condition, question types, formats (one module per format)
  benchmarks/    one Benchmark per dataset (sources/), distractor sampling, download, JSONL files
  prompts/       prompt wording (templates.py) and build_prompt(question, condition)
  scoring/       normalization, open-answer and multiple-choice scoring
  llm/           LLM backends (Hugging Face transformers), device selection
  pipeline/      run configs, runner, run folders (records, manifest, logs), summaries
  cli/           command-line arguments (parser.py) and what each command does (commands.py)
  main.py        entry point: parse the command line, call the command's handler
configs/         experiment presets: smoke, pilot, full
docs/            project notes, e.g. the migration from the proof of concept
legacy/          the proof of concept (reference only)
```

## Development

```bash
uv run pytest                 # tests; no model or data download needed
uv run ruff check src tests   # lint
uv add <package>              # add a dependency (uv add --dev <package> for tools)
```
