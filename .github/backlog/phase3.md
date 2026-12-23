# Phase 3 backlog

The scrum master works from this file ([agent](../agents/scrum-master.agent.md)). Workers get one card each
([worker](../agents/kgfb-worker.agent.md), [verbalizer](../agents/verbalizer.agent.md)).
Status values: `todo` · `in-progress` · `review` · `waiting-human` · `done` · `blocked`.

## Goals

1. Clean up the branch: refactor the new code against `main` until `ruff` and Pylance/pyright pass and the code
   reads as cleanly as `main`. Remove everything about KG embeddings.
2. Add new models: Gemma 4 E4B and a comparable Qwen.
3. Reasoning up to 4k tokens, with a loop guard. Runs must stop and resume over several nights on several
   RTX 4070 Ti stations.
4. Real natural language instead of the naive `head relation tail.` template.
5. Measure noise (distractors), and run experiments without noise and with noise set as a ratio of the gold
   evidence size.
6. 3 subgraph seeds for confidence intervals.
7. Ablation: remove part of the gold evidence and see whether the model still answers, from its own knowledge or by
   copying an entity from the context.

## Evidence collected before planning (2026-12-16)

Source: `runs/2026-12-07_2207_reasoning_qwen0.8b_…_limit100`, Qwen3.5-0.8B with thinking, budget 512, greedy,
CUDA. It has 1000 predictions (BioStrat-QA and HiddenPathQA, 5 conditions × 200 each; ChronoQG not reached).

| Finding | Number |
| --- | --- |
| Thinking hit the 512 budget (forced) | **1000/1000 (100%)**. 512 is far too small. |
| Exact loop within 512 tokens (the tail is ≥3 back-to-back copies of one block, period ≤256, span ≥24 tokens) | 221/1000 (22%) |
| Loop period | 1–8: 3 · 9–32: 162 · >32: 56. Typically the model re-lists the same triples. |
| Loops per condition (of 200) | turtle 72 · edge_list 52 · natural_language 45 · no_kg 35 · json 17. **The loop rate depends on the format, so it is a result in its own right.** |
| Hits@1, looping vs not looping | 0.217 vs 0.264 |
| Throughput | **15.7 tokens/s**, median 33 s per generation (HF `generate`, batch 1, prompt ≈700 tokens) |

Model facts (HF API): `Qwen/Qwen3.5-4B` has 4.66B parameters and was created 2026-02-27. `google/gemma-4-E4B-it` has
8.0B parameters (per-layer embeddings included) and was created 2026-03-02. In bf16, E4B is about 16 GB, which is
**more than the 12 GB of an RTX 4070 Ti**. Newer Qwen models are unusable: Qwen3.6 exists only as 27B / 35B-A3B, and
Qwen3.8 (2026-08) is newer than ChronoQG (2026-07) and BioStrat-QA (2026-08), so it fails the contamination rule.

## Decisions (made by the scrum master; the user can override)

| ID | Decision | Why |
| --- | --- | --- |
| D1 | KG embeddings are removed completely: `kge/`, soft prompts, `train-kge`, `kgfb slices --split train`, `kge_dir`, the `kg_embedding` condition, their docs and tests. Readers still accept old prediction files that contain extra fields (`soft_tokens`). | User decision. |
| D2 | Models: Qwen3.5 0.8B / 2B / **4B** and Gemma 4 E2B / **E4B**, each with thinking off and on (10 model configs). Gemma E4B runs in bf16 with its per-layer embedding table on the CPU if that fits 12 GB and gives the same greedy output (T02). Otherwise it uses the official QAT checkpoint `google/gemma-4-E4B-it-qat-w4a16-ct` (2026-06-05), recorded as a separate model. | The comparable pair is about 4–5B effective, all models are older than every benchmark, and they fit the GPU. |
| D3 | Thinking budget is 4096 tokens. The loop guard is on. When a loop is detected, thinking is cut after the first copy of the loop, then the existing budget-forcing note and closing delimiter are appended and the model answers. This is the same path as hitting the budget, only earlier. Every prediction records `thinking_stop` (`closed` / `budget` / `loop`). The guard parameters start at the values from the evidence above and are frozen after the T11 pilot. | Under greedy decoding the guard does not change a single token of a trace that does not loop. Repetition is self-reinforcing (Xu et al. 2022, "Learning to Break the Loop"), so a trace that has repeated a block 3 times almost never recovers. Every loop caught at about 400 tokens saves about 3.7k tokens out of 4096. The loop rate per format becomes a reported metric. Rejected alternatives: `repetition_penalty` and `no_repeat_ngram_size` change every token, including answers and entity names. Sampling would break the greedy rule. |
| D4 | Seeds: the question sample stays fixed (the same 100 question ids per benchmark as the current slices). **Subgraph seeds {0, 1, 2}** choose the distractors and the triple order. Decoding stays greedy. Confidence comes from the spread over seeds plus a bootstrap over questions. | The format effect must not depend on one random subgraph. Greedy decoding keeps the model as the only deterministic component. |
| D5 | Noise means distractor triples. Main grid: `fill_to_40` (as in phase 2). Noise experiment: `ratio` r ∈ {0, 0.5, 1, 2, 4, 8} × \|evidence\|. Distractor sets are nested (a higher r only adds triples), and the relative order of triples is the same at every level. | Changing the noise level is then the only change. Nested sets make the curves monotone in what the model sees. |
| D6 | Ablation variants: `drop_answer_hop` (evidence triples that contain a gold answer), `drop_first_hop` (evidence triples that contain a topic entity), `drop_one_random` (one evidence triple, seeded), `drop_all_evidence` (only distractors remain; this is not the same as `no_kg`). Ablation runs on top of `fill_to_40`. Same prompt as the main grid. Replies are classified as `gold` / `context_entity` (wrong, but named in the given facts) / `outside` (wrong, not in the facts) / `empty`, and each record gets `answer_in_context`. | This separates "answers from its own knowledge" from "copies from the context". `no_kg` is the parametric baseline. |
| D7 | `natural_language` = one fluent sentence per triple from reviewed per-relation templates (verbalizer agent), in the given triple order, with entity names verbatim. The old template stays as the condition `natural_language_naive`. | It composes over seeds, noise and ablation, and it can be checked (every fact present, nothing added). There are ~420 relations against ~30k triples. |
| D8 | Runs: one model per station per night (the model is loaded once). Within a model, the order is round-robin over benchmarks, question by question, with all variants × conditions of a question together. A partial night therefore still gives complete paired blocks. `--until` stops cleanly before the deadline. Identical prompts are generated once per model. | Night-time, multi-station operation. Paired statistics need complete blocks. |
| D9 | Lint: a ruff rule set agreed in T01 plus pyright `standard` (Pylance uses pyright) in `pyproject.toml`. Both are clean on `src` and `tests`. | User decision ("ruff and Pylance"). |
| D10 | Template rendering rules for T08b. (a) ChronoQG: `start == end` → `template_point`, `start != end` → `template_time`, no time → `template`. A triple with only one time field is a `verbalization check` error. (b) If the name in the last placeholder ends with `.` and the template ends with that placeholder followed by `.`, the template's final period is dropped (no `..`). Names stay verbatim. (c) BioStrat-QA keeps the neutral "One of {head} and {tail} …" form for relations that PrimeKG stores in both directions. Choosing a direction from entity types would add information that the triple does not carry. | From the T08a report. All three keep "every fact present, nothing added" checkable. |
| D11 | Stations run **Linux** (O1). Night scheduling uses cron and `scripts/night.sh` only, with no Windows wrapper. vLLM is allowed as a T05 candidate. | User answer, 2026-12-16. |
| D12 | The stations share a file system (O2), so all stations of a campaign write into **one run folder**. Concurrent appends to one file are not safe on network file systems, so each session writes its own `predictions/<host>-<session>.jsonl`. Readers take the union by work-unit key. A station claims a model by creating `locks/<model key>.lock` atomically (`O_CREAT \| O_EXCL`). The lock holds the host, the pid and a heartbeat that is refreshed every minute. A lock whose heartbeat is older than 10 minutes is stale. `kgfb merge` remains only for run folders copied from elsewhere. Each station keeps its own Hugging Face cache (`HF_HOME` on a local disk). The slices and aliases are read from the shared repo. | Because of the shared file system, no copying step is needed, and parallel stations never write to the same file. |
| D13 | Ablation with an "answer `unknown`" instruction (O3, the user is undecided): it is **not** in the plan. The main ablation keeps the main-grid prompt, so it stays comparable with the other experiments, and D6's reply classes already separate parametric answers from copied context. The scrum master raises it again after the P4 results, if many `outside` answers suggest that models invent answers rather than abstain. | It is a different prompt, so it would be a separate experiment with its own budget. |
| D14 | Untracked `pipeline/`, `docs/benchmarks.md` and `docs/pipeline-and-results.md` (O4): **never touch them**. Never stage, move or delete them. The user will remove them. | User answer, 2026-12-16. |
| D18 | `triple_order: grouped_by_subject` in **every** phase-3 config, the main grid included. | User, 2026-12-23. JSON and Turtle group by subject anyway, so `as_built` mixes format with order (2026-12-07: the 0.8B Turtle gap to `edge_list` on HiddenPathQA shrinks from 22 to 12 points at equal order). It also puts the main grid's `fill_to_40` on the same footing as the noise curves. The `as_built` run of 2026-12-07 is not directly comparable. |
| D19 | Backend rule (O9, O10): per (backend, batch size) pair, exact match ≥ 97% on the no-thinking replies and Hits@1 within ±1 point of `hf`. Thinking traces are reported, without a threshold. Replies that depend on the batch composition are accepted within this rule, also after a resume or in a shard; a canary difference then has to be read with this in mind. | User, 2026-12-23. |
| D20 | vLLM is a reserve only (O11): `hf_batched` is the intended backend for all 5 models. vLLM is measured in T05b and considered only if `hf_batched` is too slow. If it turns out to be unnecessary, **remove it** (backend, tests, bench support, docs). | User, 2026-12-23. vLLM cannot offload E4B's per-layer table (D17), and a campaign uses one backend. |
| D21 | Backend `hf` (one prompt at a time) for **all** models and experiments; supersedes the `hf_batched` part of D20. Prompts are read in pieces of 2048 tokens (`PREFILL_CHUNK_TOKENS`). | User, 2026-12-23, after T05b: only Gemma E4B at batch 4 passes D19, and it saves only about 25% of the thinking time. One backend keeps the models comparable, and no reply depends on its batch. |
| D22 | The loop guard keeps its settings: thinking is cut at 3 back-to-back copies of a block (period ≤ 256 tokens, span ≥ 24). | Measured 2026-12-23 at the user's request (`scripts/check_loop_guard.py`): the 51 looped `hf` prompts of T05b (Qwen 0.8B 22, 2B 20, 4B 9) answered again without the guard, up to 4096 tokens. **None closed its thinking**; Hits@1 23 with the guard, 22 without (0 gained, 1 lost). Replayed on these traces, 4 to 20 copies give no more hits, only longer thinking. With 0 of 51, up to about 6% of loops could still end on their own (95% bound). |

## Answered questions (2026-12-16)

O1 Linux → D11 · O2 shared file system → D12 · O3 undecided → D13 · O4 do not touch → D14 · O5 not now → *Parked*.

## Open questions (from wave 1, 2026-12-22)

- **O6** `triple_order: grouped_by_subject` regroups a variant by subject in order of first appearance, so an added
  distractor can move whole groups: "same relative order across noise levels" holds only for `as_built`. Accept, or
  order subjects by a seeded hash?
  → **D16** (user, 2026-12-22): seeded hash. `order_triples` ranks subjects, then relations, by
  `sha256(seed|question id|name)`, triples inside a relation keep the variant's hash order. Measured on the slices:
  evidence order changed between r0 and r8 in 25 / 76 / 22 questions (Bio / HPQA / Chrono) before, 0 after. Triple
  order is a controlled factor, not a studied one: the 3 subgraph seeds average over it, and noise and ablation
  configs (T09) use `grouped_by_subject`, since JSON and Turtle group by first appearance on their own.
- **O7** ChronoQG `r8`: 10 questions have evidence of 26–35 triples and need 208–280 distractors (> pool 200). Raise
  the pool for ChronoQG, drop `r8`, or report them as capped (`distractor_triples` records the real count)?
  → **D15** (user, 2026-12-22): keep them with fewer distractors (the whole pool). The README says so; T10 marks
  these questions as capped in the noise curves (real ratio = `distractor_triples / evidence_triples`).
- **O8** D2 equivalence: a CPU reference can differ from CUDA for reasons unrelated to offload. Is "same greedy
  output" checked against CPU (`scripts/check_offload.py --reference-device cpu`) good enough, or do we accept the
  QAT fallback without that check?
  → **D17** (user, 2026-12-22): Gemma 4B is **E4B bf16 with the per-layer-embedding offload**. Safetensors headers:
  E4B 15.99 GB = per-layer table 5.64 + language model 8.06 + `embed_tokens` 1.34 + audio 0.62 + vision 0.34; QAT
  11.51 GB with the per-layer table still bf16, so QAT needs the offload as well. Image and audio encoders always stay
  on the CPU (~9.4 GB of weights on the GPU). Equivalence is checked where it is exact: `scripts/check_offload.py`
  compares the offloaded lookup with the GPU lookup bit for bit for every token id (a lookup and one bf16 multiply,
  so it must match), instead of whole replies against a CPU model. QAT only if T11 shows an OOM at 4.8k tokens; it is
  then reported as a separate model.

## Open questions (from wave 2, 2026-12-22; settled with the user on 2026-12-23)

- **O9 (T05)** Selection rule: does "exact match ≥ 97% and Hits@1 within ±1 point" apply per (backend, batch size)?
  Is there a threshold for thinking traces (first diverging token), or are they only reported?
  → **D19**: per pair; traces only reported.
- **O10 (T05)** Batch composition: with `hf_batched`, a reply can depend on which prompts share its batch (padding,
  kernels). A resumed or sharded session forms other windows, so the same unit may get another reply, and the T03
  canary may report drift. Accept within the O9 threshold, or require batch-invariant output?
  → **D19**: accepted within the threshold.
- **O11 (T05)** vLLM cannot keep Gemma E4B's per-layer table on the CPU (D17), and the card asks for one backend per
  campaign. If vLLM wins, either E4B runs on another backend (breaks "one backend") or vLLM is out. vLLM 0.35 pins
  torch 2.14 (project: ≥ 2.15), so it lives in a separate venv.
  → **D20**: `hf_batched` for all models; vLLM is a reserve, removed later if not needed. After T05b: `hf` (**D21**).
- **O12 (T07)** Add an `r16` level? `fill_to_40` is ≈ r19 (Bio) / r12 (HPQA) / r3 (Chrono), beyond r8 for two
  benchmarks; T07 recommends keeping D5 and reporting `fill_to_40` at its real ratio.
  → Not added; D5 stays, `fill_to_40` is reported at its real ratio (user).
- **O13 (T08v)** Odd source directions kept verbatim (HPQA `debut participant`, `possible treatment`); ChronoQG
  `child` with a year reads "was a parent of X in 1884". Leave, or adjust the template wording?
  → Left as is: 6 triples in all, only in distractor pools, none in evidence.
- **O14 (analysis)** Old phase-2 runs contain `natural_language` from the naive renderer; `kgfb analyze` labels it
  `natural_language`. Only matters if old runs are pooled with new ones (README notes it).
  → Old runs are not pooled with phase-3 runs.
- **Found and fixed 2026-12-23:** `triple_order` is not in the work-unit key, so `kgfb analyze` on an `as_built` and a
  `grouped_by_subject` run silently kept the first row of each shared unit. `analyze` now refuses such run folders,
  and those that differ in decoding settings or input files (PR #15 review).
- **For T09/T11 (measured 2026-12-23):** ChronoQG prompts at `r8` reach 11.9k tokens (JSON, Qwen tokenizer; 54 of 100
  questions above 4k, 20 above 8k; at most 2.3k at `fill_to_40`). The vLLM context is sized for that; peak VRAM of
  `hf_batched` at `r8` is not covered by the 700-token benchmark of T05b, so the pilot should include such a prompt.
  Measured the same day with `hf` and a 12k-token prompt: Qwen3.5-4B runs out of memory in the reference kernel of its
  linear attention, which holds the whole prompt at once. Hence reading in pieces (D21); on Qwen3.5-0.8B (Mac,
  float32, three 6k-token prompts) tokens and first-token logits are identical. Confirmed on the stations with a
  12k-token prompt: peak 8.7 GiB for Qwen3.5-4B (OOM before) and 9.4 GiB for Gemma E4B (10.9 before).

## Open questions (from wave 3, 2026-12-23)

- **O15 (T09)** P4 with thinking: Qwen3.5-4B and Gemma E4B, `drop_answer_hop` and `drop_all_evidence`, formats
  `edge_list`, `natural_language`, `json` (33 GPU hours). The whole grid for the same two models would be about 88.
  Keep the cut, or run it whole?
  → Keep the cut (user, 2026-12-23). A left-out ablation or format can be added later as its own config, without
  repeating units, if P4 without thinking shows that it matters.

## Parked (not planned; the user may come back to it)

- **P-big: a larger model pair.** Gemma 4 12B (`google/gemma-4-12B-it`, 2026-05-23, older than every benchmark) and
  Qwen3.5-9B (2026-02-27) do not fit in bf16 on 12 GB. Options: Google's official QAT checkpoints
  (`google/gemma-4-12B-it-qat-w4a16-ct`, 2026-06-05) and a 4-bit Qwen3.5-9B. A quantized model is a different model,
  so record it separately in the catalog. Do it after T05: it needs the backend that T05 picks and the catalog entries
  from T02.
- **P-abstain:** the "answer `unknown`" arm of the ablation (D13).

## Compute budget (order of magnitude; superseded by the T05b outcome under card T05, T11 refines it)

Main grid with thinking: 300 questions × 5 context conditions × 3 seeds × 5 models, plus `no_kg` once per model, is
about 24k generations of up to 4096 thinking tokens. At 15.7 tokens/s that is **~600–1000 GPU hours**. Three stations
for 9 hours a night give 27 GPU hours per night, so it would take **4–5 weeks**. The same grid without thinking is about
10 GPU hours. That is why T05 (throughput) is a gate before long runs, and T09 orders the experiments:

1. P1: main grid, no thinking, 3 seeds, 5 models.
2. P2: main grid, thinking, seed 0.
3. P3: noise (no thinking), seed 0, then seeds 1–2.
4. P4: ablation (no thinking), seed 0, plus thinking for one Qwen and one Gemma.
5. P5: main grid, thinking, seeds 1–2.

## Interface contract (cards running in parallel build against it)

```text
Work-unit key        (benchmark, question_id, variant, model, condition)
Variant id           built only by models/variants.py: Variant.id
                     "s{seed}" + (".n{noise}" unless noise == fill_to_40) + (".a-{ablation}" unless ablation == none)
                     e.g. s0 · s1.n2 · s0.n0 · s2.a-drop_answer_hop
Variant              Variant(seed: int, noise: str, ablation: str)       noise: "fill_to_40" | "r{ratio}"
materialize          materialize(question, variant) -> tuple[Triple, ...]   pure, deterministic, in models/variants.py
build_prompt         build_prompt(question, condition, order, triples)      the triples come from materialize
RunConfig            config.variants() -> list[Variant]                      cartesian product of the subgraph: section
Config               subgraph: {seeds: [0], noise: [fill_to_40], ablation: [none]}   (defaults shown)
PredictionRecord +   T06: variant, subgraph_seed, noise, ablation, evidence_triples, distractor_triples,
                          subgraph_sha256, answer_in_context
                     T04: thinking_stop, loop_period, loop_start_token, reasoning_tokens_generated
                     T03: station, session, reused_from
Readers              summary/show/analyze accept records without these fields (old runs)
```

## Waves and merge order

| Wave | Cards (parallel) | Merge order |
| --- | --- | --- |
| 0 | T01 (alone in the code) · T08a (data only) | T01, then T08a |
| 1 | T02 · T04 · T06 · T03 | T02 → T04 → T06 → T03 |
| 2 | T08v (data) · T07 · T10, then T08b · T05a; T05b (human) | T08v → T07 → T10 → T08b → T05a |
| 3 | T09 → T11 (human) → T12 | – |

### Wave 1 plan (2026-12-22)

Integration branch is now `main` (PR #13 merged `feat/reasoning-budget-forcing` in `ee349a4`). Worktrees live in
`../kgfb-wt/<ID>` on branches `phase3/<ID>`; the git-ignored `data/raw` and `runs` are symlinked from the main checkout.

- **Round A (parallel):** T02, T04, T06. Shared files are split by section: `llm/huggingface.py` (T02 loading,
  T04 generation), `pipeline/records.py` and `pipeline/config.py` (T04 thinking/`generation:`, T06 variant
  fields/`subgraph:`), `configs/` (T02 model lists, T04 thinking budget). Conflicts are resolved at merge, in the
  order T02 → T04 → T06.
- **Round B:** T03 starts from `main` after T06 is merged, so it builds on `config.variants()` instead of rebasing.
- The development machine is a Mac without CUDA: GPU measurements of T02 (peak VRAM, tokens/s) are reported as
  "not measured" and move to T05/T11.
- **Result:** wave 1 done on 2026-12-22 (T02 `cbfcec6`, T04 `dd70bfd`, T06 `04a18b4`, T03 `67c5b0c`; DoD green,
  344 tests). Next: wave 2 (T05 needs a GPU station; T08b, T07, T10 can run here).
  Merged to `origin/main` as PR #14 (`7152273`, squash), together with D16/D17 and the Copilot review fixes.

### Wave 2 plan (2026-12-22)

Base: `main` at `7152273`. Worktrees and symlinks as in wave 1. At most 3 cards at once.

- **Coverage gap found while planning:** the v2 distractor pools use relations the T08a templates never saw.
  BioStrat-QA 18/18 covered; HiddenPathQA 481 relations in evidence + pools, **158 without a template**; ChronoQG
  118, **46 without a template**. That is the new data card T08v, which T08b's check depends on.
- **Round A (parallel):** T08v (verbalizer, data only: `data/verbalization/*.yaml`), T07 (noise audit), T10
  (analysis). T07 and T10 both create the `analysis/` package: T10 owns `analysis/__init__.py`; T07 adds only
  `analysis/noise.py` and its CLI command. Both add one CLI command each (small, additive; conflicts at merge only).
- **Round B:** T08b after T08v is merged (its check must report 0 problems), and T05a in parallel (disjoint files:
  `llm/` backends vs `models/formats/`).
- **Human, needs the RTX 4070 Ti station:** T05b (throughput and equivalence measurements with the T05a script),
  plus `scripts/check_offload.py` (D17). These two gate T09's compute estimates and T11.
- The worker instructions no longer ask for a `Co-authored-by` trailer (user preference: commits are the user's).
- **Result:** wave 2 done on 2026-12-22 on branch `feat/phase3-wave2` (T08v `e9e6486`, T07 `7701e7e`, T10 `ea2f87c`,
  T08b `bbc6ac7`, noise-audit fix `1555903`, T05a `cd23c37`; DoD green, 481 tests). Waiting for the station: T05b
  and `check_offload.py`. Open: O9–O14 (decide together when planning wave 3).

---

## T01: Clean up the branch, refactor, remove KGE

- **Status:** done · **Agent:** kgfb-worker · **Depends:** – · **Owns:** everything (runs alone)
- **Outcome:** merged in `cef75a7` (branch commits `6a85881`, `14b205d`). KGE removed. Runner, manifest and summary
  refactored, with prompts and scores identical on 4000 prompts. Ruff `E,F,I,UP,B,SIM,RUF` at `line-length = 130`
  (`RUF012` ignored) and pyright `standard`. New dev dependencies: `pyright`, `pandas-stubs`; `pyrefly` removed.
  `load_saved_config` lets old run folders with `kge_dir` and `soft_tokens` still resume, summarize and show.
  Small fixes found by pyright: LatamQA `triple[:3]` join, and a clear HiddenPathQA error for a missing id.
  `config_hash` changes for every config. `configs/full_text.yaml` removed (duplicate of `full.yaml`). Diff vs `main`
  in `src`+`tests` went from 54 files, +2484/−200 to 48 files, +1822/−332. DoD green (218 passed). Smoke
  `--limit 1` (`no_kg`+`json`) passed on an RTX 3060 Laptop GPU.
- **Brief:** `main` is the style reference. Clean up the code this branch adds or changes against it
  (`git diff main...HEAD`), so that it reads as cleanly as `main`. Remove everything about KG embeddings (D1):
  `src/kg_format_benchmark/kge/`, `llm/soft_prompt.py`, `pipeline/kge_training.py`, `configs/kge.yaml`,
  `tests/test_kge.py`, `Condition.KG_EMBEDDING`, `Prompt.soft_facts` and the `<kg-embeddings>` placeholder,
  `Generation.soft_tokens`, `PredictionRecord.soft_tokens`, `kge_dir`, the encoder parts of `runner.py` and the
  manifest, `HuggingFaceLLM._generate_soft`, `soft_inputs`, `_encode_facts`, the `model`/`tokenizer` properties
  that only training needs, `cli train-kge`, `slices --split train`, and `build_training_slices` /
  `training_slice_path`. Also remove the KGE parts of the README, `CLAUDE.md` and `docs/second-phase.md` (add a
  short "removed in phase 3" note). Then refactor for readability: shorter functions, building the manifest and
  model settings out of `_run_model`, no inline dict soup, no comments that restate the code. Add a ruff rule set to
  `pyproject.toml` (start from `E, F, I, UP, B, SIM, RUF`; choose `line-length` so that `main`'s code needs almost no
  changes) and `[tool.pyright] typeCheckingMode = "standard"` (add `pyright` as a dev dependency with
  `uv add --dev pyright`). Fix every finding in `src` and `tests`. Do not change behaviour beyond the removal. Do not
  touch the untracked `pipeline/`, `docs/benchmarks.md` or `docs/pipeline-and-results.md` (O4).
- **Acceptance:** `grep -ri "kge\|soft_prompt\|kg_embedding\|soft_tokens" src tests configs README.md` finds only
  the compatibility note. The DoD is green. `uv run kgfb run configs/smoke.yaml --limit 1` still works with
  `no_kg` + `json`, or the worker states that no GPU or model was available. The report lists every file removed and
  the diff size against `main` before and after.

## T02: New models, Qwen3.5-4B and Gemma 4 E4B

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T01 · **Owns:** `llm/catalog.py`, `llm/device.py`,
  model loading in `llm/huggingface.py`, `pipeline/naming.py` (aliases), `configs/` model lists, `tests/test_llm.py`
- **Outcome:** merged in `cbfcec6` (branch commit `63c73f2`). Qwen3.5-4B / Gemma 4 E4B are defaults (`qwen4b`,
  `gemma4b`); QAT checkpoint as separate entry `gemma4b-qat` (not default). `offload: per_layer_embeddings` with own
  placement hooks (accelerate's `dispatch_model` streams CPU weights to the GPU every forward); a tiny random Gemma 4
  gives identical greedy tokens with and without it. `dtype: auto` = bf16 on CUDA; manifest records dtype and offload.
  Release dates unchanged. GPU numbers not measured (no CUDA): `scripts/check_offload.py` is the human harness (T11).
- **Brief:** Make `Qwen/Qwen3.5-4B` and `google/gemma-4-E4B-it` first-class models (D2): run-folder aliases
  `qwen4b` / `gemma4b`, thinking on and off, and the release dates checked against the HF API (`createdAt`) and the
  model cards. Update `GEMMA4_RELEASE` if the official date differs. The target GPU is an RTX 4070 Ti with 12 GB. Qwen
  4B in bf16 is about 9.3 GB and should fit, but measure the peak memory at a context of 4.8k tokens. Gemma E4B in bf16
  is about 16 GB and does not fit. Add an optional `device_map`-based offload that keeps the per-layer embedding table
  (`embed_tokens_per_layer`, or whatever it is called in transformers' Gemma 4) on the CPU and the rest on the GPU.
  Turn it on per model with `offload: per_layer_embeddings` in the config and record it in the manifest. Verify
  greedy equivalence: 20 fixed no-thinking prompts with and without offload, compared on a machine that can run both
  (CPU reference). If offload does not work, document the QAT checkpoint fallback (D2) as a separate catalog entry.
  Make `dtype: bfloat16` the effective default on CUDA.
- **Acceptance:** catalog entries and the contamination check pass for all 5 models. A unit test covers the offload
  device map (built as a pure function, no download). The README Models table is updated. The report gives peak VRAM
  and tokens/s per model, or "not measured: no GPU", which leaves this item for T11.

## T03: Run architecture for nights on several stations

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T01 (rebase onto T06 before merge) · **Owns:**
  `pipeline/runner.py`, `pipeline/run_dir.py`, `pipeline/manifest.py`, new `pipeline/schedule.py` and
  `pipeline/merge.py`, `cli/`, `scripts/`, `configs/reasoning_*.yaml` (to consolidate), `tests/test_pipeline.py`,
  `tests/test_cli.py`
- **Brief:** Make runs safe to stop and resume across nights and stations (D8, Linux only (D11), one shared run
  folder on a shared file system (D12)). Items 4 and 10 below follow D12, and so does the README example. It must have:
  1. `kgfb run CONFIG --run-dir PATH`, which is idempotent: it starts the run, or resumes it if `PATH` exists with
     the same `config_hash` (refuse on a mismatch).
  2. `--models KEY…` to run a subset (one model per station) and `--shard K/N` (a stable hash of the work-unit key).
  3. `--until HH:MM` / `--max-hours H`: before each unit, stop if `now + 1.5 × mean unit seconds` would pass the
     deadline. The status becomes `paused` and the exit code is 0. SIGINT/SIGTERM (CTRL_BREAK on Windows) finish the
     current unit, then pause. A second signal aborts.
  4. Durable appends: `flush` + `os.fsync` per record, into the session's own `predictions/<host>-<session>.jsonl`
     (D12). Old runs that have a single `predictions.jsonl` are still read. On resume, a truncated last line is
     dropped and logged. Each station claims a model with an atomic `locks/<model key>.lock`. The lock holds the host,
     the pid and a heartbeat, and it goes stale after 10 minutes. The manifest is updated by write-to-temp + rename,
     with one session file per station under `sessions/`, so two stations never overwrite each other's manifest.
  5. Work order: model, then round-robin over benchmarks, then question, then (variant × condition), using
     `config.variants()` from the contract.
  6. Prompt dedupe: a unit whose rendered prompt was already generated for that model reuses the reply and gets
     `reused_from`. This covers `no_kg` across seeds, noise levels and ablations.
  7. Canary: at the start of each session, 8 fixed no-thinking prompts per model are compared with `canary.jsonl`
     (written by the first session). A mismatch is logged and stored in the manifest, which catches drift across
     stations.
  8. Each session appended to the manifest: host, GPU name and VRAM, driver, CUDA, torch and transformers versions,
     git commit, start, stop, reason, units done.
  9. `kgfb status RUN_DIR`: done/total per model and benchmark, and the ETA.
  10. Readers (`summary`, `show`, `status`) take the union of every predictions file by key and report duplicates
      whose replies differ (the same unit generated on two stations). `kgfb merge OUT RUN_DIR…` does the same for
      run folders copied from elsewhere: it checks for the same `config_hash` and slice hashes.
  11. A CUDA OOM empties the cache and retries once, then writes an error record.
  12. A thin night wrapper `scripts/night.sh RUN_DIR CONFIG MODEL_KEY` (it runs `uv sync --frozen`, sets a local
      `HF_HOME`, starts the run with `--until`, and logs to the run folder). The README shows a crontab example that
      starts at 20:00 and stops at 07:30 (D11). It replaces `scripts/run_reasoning.sh` and
      `configs/reasoning_<model>.yaml`.
  Keep the runner readable: scheduling, durability and merging each go in their own module.
- **Acceptance:** with a fake LLM, the tests show that start, pause at the deadline, resume and finish give the same
  `predictions.jsonl` as one uninterrupted run (same keys, same order of rows within a session). The tests cover a
  truncated last line, a lock conflict and a stale lock, two sessions writing to one run folder concurrently (a fake
  LLM in two processes), shard disjointness and union, a duplicate/merge conflict report, and dedupe. The README
  has a "Night runs" section. The DoD is green.
- **Outcome:** merged in `67c5b0c` (branch commits `ff3f4d1`, `ef453e6`, `d89c98c`; started from `main` after T06,
  so no rebase). New modules `schedule.py`, `locks.py`, `canary.py`, `merge.py`, `status.py`. Run folder: `sessions/`,
  `predictions/<host>-<session>.jsonl` (fsync per record), `locks/`, `canary/`, `logs/`; old `predictions.jsonl`
  still read. `kgfb run CONFIG --run-dir … --models … --shard K/N --until HH:MM`, `kgfb status`, `kgfb merge`.
  Per-model `configs/reasoning_*.yaml` and `scripts/run_reasoning.sh` replaced by `configs/reasoning.yaml` and
  `scripts/night.sh`. Windows signals out of scope (D11). 344 tests.

## T04: 4k thinking and the loop guard

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T01 · **Owns:** `llm/thinking.py`, `llm/reasoning.py`,
  new `llm/loops.py`, the generation path in `llm/huggingface.py`, thinking fields in `pipeline/records.py`, the
  `generation:` section of `pipeline/config.py`, the loop columns in `pipeline/summary.py`, `tests/test_thinking.py`,
  new `tests/test_loops.py`
- **Brief:** Implement D3. `DEFAULT_THINKING_BUDGET = 4096` and update the configs and README.
  `llm/loops.py: find_loop(token_ids, *, min_repeats=3, max_period=256, min_span=24) -> Loop | None` is a pure
  function. A loop is a tail made of at least `min_repeats` back-to-back copies of one block of length `period` with
  `period × repeats ≥ min_span`. It returns the start of the first copy, the period and the number of repeats. Add a
  `transformers.StoppingCriteria` that checks it every 8 steps on the last `max_period × min_repeats` ids and works
  per row of a batch (T05 may batch). In the thinking phase, a detected loop cuts the ids to `start + period`, then
  `FORCED_END_NOTE` and the closing delimiter are appended and the model answers, exactly as at the budget.
  Records: `thinking_stop`, `loop_period`, `loop_start_token`, `reasoning_tokens` (kept) and
  `reasoning_tokens_generated` (decoded). Config: `generation.loop_guard: {enabled, min_repeats, max_period,
  min_span}`, recorded in the manifest. The summary gets a `loop_rate` and a `thinking_stop` breakdown per condition.
  Add `kgfb loops RUN_DIR [--min-repeats …]`, which replays `find_loop` on stored reasoning (re-tokenized with the
  model's tokenizer) and prints detections and tokens saved per condition, to tune the guard on old runs. The answer
  phase keeps 48 tokens and no guard. Tidy-ups found in the post-T01 review: define the default thinking budget once
  (it is duplicated today in `llm/huggingface.py` and `GenerationSettings`). Name the thinking modules by what they do,
  so that the split of reasoning from the answer, budget forcing and loop detection are three clearly named modules
  rather than the confusable `reasoning.py` / `thinking.py`.
- **Acceptance:** unit tests cover: no false positive on non-repeating text and on legitimate lists of distinct
  triples; period-1 and period-31 loops are detected; `min_span` is respected; with a fake `complete`, a trace that
  does not loop is bit-identical with the guard on or off; a looping trace is cut and answered.
  `kgfb loops` on the run from the evidence above reports about 22% detections at the default settings. The DoD is
  green.
- **Outcome:** merged in `dd70bfd` (branch commit `4f25868`). Modules `llm/reasoning_split.py`,
  `llm/budget_forcing.py` (`DEFAULT_THINKING_BUDGET = 4096`, `ThinkingStop`), `llm/loops.py` (`find_loop`,
  `LoopGuard`, `LoopCriteria`). `generation.loop_guard` on by default (old saved configs load with it off).
  `kgfb loops` on the evidence run: 218/1000 on BioStrat+HPQA (21.8%; per condition turtle 72, edge_list 50,
  natural_language 45, no_kg 34, json 17); ChronoQG traces loop less (11%).

## T05: Throughput gate

Split on 2026-12-22, because the development machine has no CUDA: **T05a** (worker, here) builds the backends, the
benchmark script and the equivalence harness and tests them with a fake model; **T05b** (human, on an RTX 4070 Ti
station) runs `scripts/bench_throughput.py`, and the scrum master picks the backend from its table. The Brief and
Acceptance below apply to both together; vLLM (d) is implemented in T05a only as an optional dependency group and is
measured on Linux in T05b.

- **Status:** done (T05a, T05b) · **Agent:** kgfb-worker (T05a), human (T05b) · **Depends:** T02, T04 (Linux: D11)
  · **Owns:** new `llm/` backend modules, `generation.backend` / `generation.batch_size` in config, new
  `scripts/bench_throughput.py`, `pyproject.toml` optional dependency group
- **Brief:** 15.7 tokens/s makes the thinking grid infeasible (see Compute budget). On one RTX 4070 Ti, measure
  tokens/s and peak VRAM for all 5 models with a 700-token prompt and a 4096-token completion:
  (a) the current backend;
  (b) HF with the fast kernels for Qwen3.5's linear-attention layers (`flash-linear-attention`, `causal-conv1d`),
      if transformers logs that it falls back to the slow path;
  (c) HF batched `generate` with left padding, batch sizes 4/8/16, batches grouped by prompt length, with the loop
      guard per row;
  (d) vLLM (Linux or WSL2) with prefix caching. The loop guard runs as a chunked check every 256 tokens, cutting at
      the detected position.
  Equivalence against (a): exact match of greedy no-thinking replies on 200 slice prompts, the Hits@1 difference,
  and for 30 thinking traces the first token where they diverge. Implement the fastest option that has an exact
  match ≥97% and no Hits@1 difference beyond ±1 point, behind `generation.backend` (default unchanged until the
  pilot). The same backend and batch policy must be used for every condition and model of a campaign.
- **Acceptance:** `scripts/bench_throughput.py` reproduces the table. The table and the chosen backend go into the
  card outcome and `docs/phase3.md`. The new backend passes the existing LLM tests with a fake model. The DoD is
  green.
- **Outcome T05a:** merged in `cd23c37`. `generation.backend: hf | hf_batched | vllm` (default `hf`) and
  `generation.batch_size`; `hf_batched` (left padding, length groups, per-row budget forcing and loop guard);
  `vllm` (prefix caching, loop check every 256 tokens) in a separate venv (vLLM 0.35 pins torch 2.14); runner hands
  windows of `batch_size × 4` units in D8 order to `generate_batch`. Extra `fast-kernels` (flash-linear-attention,
  Linux); `causal-conv1d` by hand. MPS smoke: `hf` vs `hf_batched` 3/3 identical; transformers logs the slow path
  for Qwen3.5 without the kernels. Open: O9–O11.
- **Outcome T05b (2026-12-23, RTX 4070 Ti 12 GB, one model per station):** backend `hf` (D21). 200 no-thinking and 30
  thinking slice prompts per model; tokens/s for a 700-token prompt and 4096 forced tokens; peak VRAM as allocated by
  torch in that test. OOM = out of memory. The fast kernels (b) and vLLM (d) were not measured.

  | Model | `hf` tokens/s | `hf` peak GiB | Batch 4: exact / Hits@1 / tokens/s | Batch 8 | Batch 16 |
  | --- | --- | --- | --- | --- | --- |
  | Qwen3.5-0.8B | 81 | 1.5 | 90.0% / +1.5 / 314 | 90.0% / +2.5 / 616 | OOM |
  | Qwen3.5-2B | 75 | 3.6 | 92.5% / 0.0 / 278 | 90.0% / 0.0 / 494 | OOM |
  | Qwen3.5-4B | 43 | 8.2 | OOM | OOM | OOM |
  | Gemma 4 E2B | 52 | 8.7 | 95.5% / 0.0 / 199 | OOM | OOM |
  | Gemma 4 E4B (offload) | 34 | 8.8 | **97.5% / 0.0** / 126 | OOM | OOM |

  Thinking with `hf` (30 prompts, so rough): the hours are for the main grid, 1800 units for one seed (`no_kg`
  included) and 4800 for three. Without thinking, three seeds take at most 0.5 h per model.

  | Model | s per unit | 1 seed | 3 seeds | Stopped by loop guard / budget |
  | --- | --- | --- | --- | --- |
  | Qwen3.5-0.8B | 19.8 | 10 h | 26 h | 22 / 5 of 30 |
  | Qwen3.5-2B | 36.0 | 18 h | 48 h | 20 / 8 of 30 |
  | Qwen3.5-4B | 52.8 | 26 h | 70 h | 9 / 7 of 30 |
  | Gemma 4 E2B | 11.4 | 6 h | 15 h | 0 / 0 of 30 |
  | Gemma 4 E4B | 16.6 | 8 h | 22 h | 0 / 0 of 30 |
  | All | | 68 h | 182 h | |

  `check_offload.py` (D17): 0 of 262144 token ids differ, peak 8.99 GiB. Found on the way: Gemma failed on CUDA,
  because `transformers` took the image encoder's CPU for the model's device (fixed in PR #16).
- **T05b commands** (Linux RTX 4070 Ti station; run the smoke lines first):

  ```bash
  uv sync
  uv run python scripts/bench_throughput.py --models Qwen/Qwen3.5-0.8B --batch-sizes 4 --plain-prompts 8 --thinking-prompts 2 --output runs/throughput/smoke.jsonl
  uv run python scripts/bench_throughput.py --output runs/throughput/a-c.jsonl                        # (a) hf + (c) hf_batched 4/8/16
  uv sync --extra fast-kernels && uv pip install causal-conv1d --no-build-isolation                    # (b), needs nvcc
  uv run --extra fast-kernels python scripts/bench_throughput.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B \
      --backends hf hf_batched --reference runs/throughput/a-c.jsonl --output runs/throughput/b-fast.jsonl
  uv sync
  uv venv ~/venvs/kgfb-vllm --python 3.13                                                              # (d)
  VIRTUAL_ENV=~/venvs/kgfb-vllm uv pip install vllm==0.35.0 pandas
  VIRTUAL_ENV=~/venvs/kgfb-vllm uv pip install --no-deps -e .
  ~/venvs/kgfb-vllm/bin/python scripts/bench_throughput.py --models Qwen/Qwen3.5-0.8B --backends vllm --batch-sizes 4 \
      --plain-prompts 8 --thinking-prompts 2 --reference runs/throughput/a-c.jsonl --output runs/throughput/d-smoke.jsonl
  ~/venvs/kgfb-vllm/bin/python scripts/bench_throughput.py --backends vllm --reference runs/throughput/a-c.jsonl --output runs/throughput/d-vllm.jsonl
  uv run python scripts/check_offload.py                                                               # D17
  ```

## T06: Slices v2: evidence, seeds, noise and ablation variants

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T01 · **Owns:** `benchmarks/**`, `models/questions/**`,
  `models/types.py`, new `models/variants.py`, `prompts/builder.py`, the `subgraph:` section and `variants()` in
  `pipeline/config.py`, the variant fields in `pipeline/records.py`, `data/slices/*.jsonl` (rebuilt),
  `tests/test_distractors.py`, `tests/test_slice_*.py`, new `tests/test_variants.py`
- **Outcome:** merged in `04a18b4` (branch commit `7ef2bce`). Slices schema 2 with `evidence` + `distractor_pool`
  (200 per question), ids and order equal to before (ChronoQG rebuilt with `--keep-question-ids`: fresh sampling
  with seed 0 reproduces only 26/100, the old sampler shared its RNG). `models/variants.py` per the contract; 5-part
  work-unit key; rows without `variant` read as `v1`. r8 cannot be reached for 10 ChronoQG questions (evidence
  26–35). LatamQA-Cine converted in place (empty pool). Open: O6–O8 below.
- **Brief:** Implement D4–D6 and the interface contract.
  1. Separate seeds: `--question-seed` (default 0) picks the questions, and the question ids must equal the current
     `data/slices/*.jsonl`. Distractor sampling no longer shares that RNG.
  2. Slice schema v2 (`"schema": 2`; reading a v1 slice fails with a clear message). Each question stores `evidence`
     (unique and in the source order) and a `distractor_pool`: up to 200 distractor-safe candidates, nearby ones
     first (they touch an evidence entity), then a fallback sample from the benchmark pool drawn with the question
     seed. The `(head, relation)` / `(relation, tail)` safety rule is applied once. This merges the two subgraph
     builders.
  3. `materialize(question, Variant)`: a seeded ranking of the pool (nearby first, each part shuffled with
     `Random(f"{question.id}|{seed}")`). Then the noise level: `fill_to_40` takes `max(0, 40 − |E|)`, and `r{ratio}`
     takes `round(ratio × |E|)` from the top of the ranking, so higher levels are supersets. Then the ablation: drop
     the evidence triples that contain a gold answer, a topic entity, one seeded random evidence triple, or all of
     them. Then the order: sort by `sha256(f"{seed}|{question.id}|{triple}")`, which keeps the relative order the
     same across levels and ablations. Distractors are never cut to make room. Evidence beyond 40 triples stays.
  4. Records get the variant fields from the contract, including `answer_in_context` (a gold answer or alias appears
     as a head or tail in the materialized triples).
  5. `prompts/builder.py` takes the materialized triples. Prompt wording does not change.
  6. Rebuild the three open-answer slices. Report the pool sizes and how many questions could not reach `r8` (pool
     too small).
- **Acceptance:** property tests: nested noise levels, order stability, safety of every pool triple, ablation removes
  exactly the specified triples, `materialize` is deterministic, and different seeds give different distractors on
  real slices. Question ids are unchanged. The README "Experiments" section documents `subgraph:`. The DoD is green.

## T07: Noise audit (measurement)

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T06 · **Owns:** new `analysis/noise.py`,
  `kgfb noise-audit` in `cli/` (small, additive), `docs/noise-audit.md`
- **Brief:** Measure how much noise the current setup adds, per benchmark and per hop count: \|E\|, \|D\| and the
  noise share \|D\|/\|S\| at `fill_to_40`; the share of nearby vs fallback distractors; distractors that name a gold
  answer or a topic entity; how often distractor relations also appear in the evidence; and the token share of the
  noise in the prompt per format (with each model's tokenizer, or one reference tokenizer if downloads are not
  allowed). Compare with the native subgraphs the benchmarks ship (HiddenPathQA graphs, RoG-style `graph` fields
  where available): how noisy is the benchmark's own context? Close with a short recommendation on whether the D5
  levels cover the realistic range.
- **Acceptance:** `uv run kgfb noise-audit` regenerates the tables in `docs/noise-audit.md` deterministically. The DoD
  is green.
- **Outcome:** merged in `7701e7e`; after T08b the audit renders the templated `natural_language` too (`1555903`).
  Noise share at `fill_to_40` ≈ 95% (Bio), 92% (HPQA), 69% (Chrono); HPQA's shipped candidate paths are far noisier
  (|D|/|E| ≈ 300), ChronoQG's evidence already contains ruled-out candidates (≥ 56% noise at `r0`). Recommendation:
  keep D5; `r16` is open (O12).

## T08a: Natural-language templates (data)

- **Status:** done · **Agent:** verbalizer · **Depends:** – · **Owns:** `data/verbalization/*.yaml`
- **Outcome:** merged in `ccb225e` (branch commit `8f8a3ce`). 419/419 relations have a template (BioStrat-QA 18,
  HiddenPathQA 326, ChronoQG 75, each ChronoQG relation with `template`, `template_time` and `template_point`).
  0 missing and 0 placeholder violations; the scrum master re-checked this independently. Self-review (100 sentences
  per benchmark, `Random(0)`): BioStrat 94 ok / 6 awkward / 0 wrong, HiddenPathQA 94/6/0, ChronoQG 98/2/0. PrimeKG
  stores edges in both directions, so 13 directional BioStrat relations use the neutral form "One of {head} and
  {tail} … the other." (see D10).
- **Brief:** Follow the verbalizer agent's procedure for every relation in the current `data/slices` of
  BioStrat-QA, HiddenPathQA and ChronoQG (about 420 relations), including temporal variants for ChronoQG.
- **Acceptance:** 0 relations without a template. Every template inserts `{head}` and `{tail}` once and verbatim.
  The self-review counts are reported (100 sentences per benchmark, 0 `wrong`).

## T08v: Templates for the relations of the v2 distractor pools (data)

- **Status:** done · **Agent:** verbalizer · **Depends:** T06, T08a · **Owns:** `data/verbalization/*.yaml`
- **Outcome:** merged in `e9e6486` (branch commit `398d9cd`). +158 HiddenPathQA, +46 ChronoQG relations (each with
  the time forms); check 0 missing / 0 violations over 36k evidence + pool triples; self-review of new relations:
  HPQA 95 ok / 5 awkward / 0 wrong, ChronoQG 96/4/0. Open: O13.
- **Brief:** Follow the verbalizer agent's procedure for every relation that occurs in `evidence` or
  `distractor_pool` of `data/slices/{HiddenPathQA,ChronoQG}.jsonl` and has no template yet (158 HiddenPathQA, 46
  ChronoQG on 2026-12-22; BioStrat-QA is complete). ChronoQG relations get `template`, `template_time` and
  `template_point`; the D10 rendering rules apply. Do not change existing templates unless one is `wrong`.
- **Acceptance:** 0 relations of evidence + pools without a template; every template inserts `{head}` and `{tail}`
  once and verbatim; self-review of 100 sentences per benchmark drawn from the new relations only (`Random(0)`),
  0 `wrong`, counts reported.

## T08b: `natural_language` condition from templates

- **Status:** done · **Agent:** kgfb-worker (asks the verbalizer to fill coverage gaps) · **Depends:** T01, T06,
  T08a, T08v · **Owns:** `models/formats/natural_language.py`, new `models/formats/natural_language_naive.py`,
  `models/conditions.py`, `models/formats/__init__.py`, `prompts/` (passing the benchmark to the format),
  `kgfb verbalization check` in `cli/`, `tests/test_formats.py`
- **Brief:** Implement D7. `natural_language` renders each triple with its benchmark's template, in the given order,
  joined by spaces. The renderer stays a pure function of `(triples, templates)`. The old renderer becomes
  `natural_language_naive`. `kgfb verbalization check` runs over every triple that any variant can produce (evidence
  plus the whole `distractor_pool`) and fails on a missing relation, a missing placeholder or a name that is not
  verbatim. Re-run the verbalizer for the relations that only appear in the v2 pools. A missing template at run time
  is a config validation error, never a silent fallback.
- **Acceptance:** check reports 0 problems on all three benchmarks. Golden tests cover a plain and a temporal triple
  per benchmark. Edge list, JSON and Turtle output is unchanged (snapshot). The DoD is green.
- **Outcome:** merged in `bbc6ac7` (branch commits `a63f3bf`, `455531b`). `models/formats/verbalization.py` (D10
  rules), `natural_language_naive`, `format_for(condition, templates)`, `build_prompt(..., seed, templates=None)`;
  the runner loads templates per benchmark and refuses a run with a missing template (`MissingTemplateError`).
  `kgfb verbalization check`: 0 problems. Config key `verbalization_dir`.

## T09: Experiment plan and configs

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T02, T03, T04, T05, T06, T08b (no abstain arm: D13) · **Owns:**
  `configs/` (one folder `configs/phase3/`; old presets reduced to smoke, pilot, full), `docs/phase3.md` (plan part)
- **Brief:** Write `configs/phase3/{pilot,main,main_thinking,noise,ablation}.yaml` with the priorities from the
  Compute budget section. Every config uses `triple_order: grouped_by_subject` (D18). Conditions: `no_kg, edge_list, natural_language_naive, natural_language, json, turtle`.
  Use the T05 numbers and `--dry-run` (or `kgfb status` on an empty run) to estimate GPU hours per config. Write a
  station schedule (which model on which station, how many nights) into `docs/phase3.md`, with copy-paste night
  commands.
- **Acceptance:** every config validates (contamination check, all variants, all conditions). The estimates and the
  schedule are in the docs. The DoD is green.
- **Outcome (2026-12-23):** `configs/phase3/` with `pilot`, `main` (P1), `main_thinking` (P2, seed 0),
  `main_thinking_seeds` (P5, seeds 1–2), `noise` (P3), `ablation` and `ablation_thinking` (P4); plan, cost and nightly
  commands in `docs/phase3.md`. About 230 GPU hours after the pilot (15 without thinking), 32 station-nights: six
  nights with six stations. Differences from the brief: `no_kg` only in the main grid (its prompt never changes); P3 and
  P4 without thinking use all three seeds at once (14 GPU hours); P4 with thinking is cut to 2 ablations × 3 formats
  (O15). `scripts/night.sh` takes several models and `SHARD=K/N`. `reasoning`, `ordering` and `full_text_nothink`
  removed. Every config ran end to end with a fake model (3 questions per benchmark), and `kgfb analyze` pooled the six
  experiments.

## T10: Analysis and statistics

- **Status:** done · **Agent:** kgfb-worker · **Depends:** T03, T06 · **Owns:** new `analysis/` package (except
  `noise.py`), `kgfb analyze` in `cli/`, `pyproject.toml` (`statsmodels` if needed), new `tests/test_analysis.py`
- **Brief:** `kgfb analyze RUN_DIR… --out reports/<name>` writes CSV and Markdown:
  - Hits@1 and F1 (strict and alias) per benchmark × model × condition: the mean over seeds, the spread across seeds,
    and a 95% CI from a cluster bootstrap over questions (2000 resamples, seed 0).
  - Paired tests against a reference format: exact McNemar per seed, Cochran's Q across formats, Holm correction.
  - A mixed-effects logistic model `hit ~ condition * model + (1 | question) + (1 | seed)`, or GEE if mixed effects
    do not converge, with the choice stated.
  - Rank stability (RQ4): Kendall's τ of the model rankings across formats and seeds.
  - Noise curves (Hits@1 against r per format) and the ablation reply classes from D6. Replies are classified from
    the records plus `materialize`, as a pure function `classify_reply`.
  - Loop rate and `thinking_stop` per format, and Hits@1 at equal prompt-token budget.
  - D15: questions whose pool cannot reach a noise level are flagged as capped; noise curves use the real ratio
    `distractor_triples / evidence_triples`. D16: triple order is controlled, not studied, so it is not a factor of
    the model (the seeds average over it).
  Everything must be recomputable from `predictions.jsonl` and the slices alone.
- **Acceptance:** unit tests on small synthetic records with known answers (a McNemar value checked by hand,
  bootstrap determinism, the classification cases). The DoD is green.
- **Outcome:** merged in `ea2f87c`. `kgfb analyze RUN_DIR… --out DIR [--reference edge_list]` writes `analysis.md` and
  CSVs (cells, mcnemar, cochran, regression, rank_stability, noise_curves, reply_classes, thinking, token_budget).
  Mixed model = `BinomialBayesMixedGLM` (variational Bayes), GEE with question clusters as fallback, method named in
  every row; Holm families = benchmark × setting. Smoke run on the 2026-12-07 runs works (read as variant `v1`).

## T11: Pilot on the stations (human)

- **Status:** todo · **Agent:** human (prepared by the scrum master) · **Depends:** T09, T10
- **Brief:** One night: `configs/phase3/pilot.yaml` (10 questions per benchmark, all 10 model configs, seed 0, main
  conditions) on two stations, with the canary compared across them. Measure: the rate at which thinking closes on
  its own at 4k, the loop rate, mean tokens, seconds per unit, OOMs, and equal canaries. Before the pilot, run
  `uv run python scripts/check_offload.py` once on a station (D17: 0 differing token ids; peak VRAM of E4B). The scrum master then freezes
  the loop-guard parameters and the backend, updates the Compute budget, and starts P1.
- **Acceptance:** a pilot report in `docs/phase3.md`, frozen parameters in the configs, and the user's go for P1.

## T12: Final documentation

- **Status:** todo · **Agent:** kgfb-worker · **Depends:** T11 · **Owns:** `README.md`, `CLAUDE.md`, `docs/phase3.md`
- **Brief:** Bring the README (models, conditions, `subgraph:`, night runs, analyze), `CLAUDE.md` (formats list,
  models, KGE removed, run architecture) and `docs/phase3.md` (what changed and why, in the style of
  `docs/second-phase.md`) up to date. Remove statements that are no longer true.
- **Acceptance:** every command in the README works on a fresh clone (smoke level). The DoD is green.
