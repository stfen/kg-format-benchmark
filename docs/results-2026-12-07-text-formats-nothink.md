# Results: text formats, three small models without thinking (2026-12-07)

The first full run of the second phase. It measures how much the serialization of the same
oracle subgraph changes accuracy (RQ1). It covers the four text formats and the closed-book
baseline, on three open-answer benchmarks, with three small models in non-thinking mode.

> **Status:** this is one run with greedy decoding and n=100 per benchmark. Differences of a few
> points between formats can be noise. Thinking mode and `kg_embedding` are not part of this run
> (see *Not covered*).

## Setup

| | |
| --- | --- |
| Run folder | `runs/2026-12-07_0954_full_text_nothink_bio-hpqa-chrono_300q_qwen0.8b-qwen2b-gemma2b_all` (git-ignored) |
| Config | [`configs/full_text_nothink.yaml`](../configs/full_text_nothink.yaml) |
| Benchmarks | BioStrat-QA, HiddenPathQA, ChronoQG: the 100-question slices in `data/slices/` (seed 0) |
| Models | `Qwen/Qwen3.5-0.8B` (rev `2fc0636`), `Qwen/Qwen3.5-2B` (rev `15852e8`), `google/gemma-4-E2B-it` (rev `4adf157`), all with `enable_thinking=False` |
| Conditions | `no_kg`, `edge_list`, `natural_language`, `json`, `turtle` |
| Triple order | `as_built` (JSON and Turtle group by subject, so their order differs from the other formats; see *Caveats*) |
| Decoding | greedy, `max_new_tokens=48`, `dtype: auto` (float16 on GPU) |
| Size | 300 questions × 3 models × 5 conditions = 4500 generations, 0 errors |
| Hardware | RTX 4070 Laptop (8 GB), torch 2.15.0+cu132, transformers 5.23.0; about 75 min |
| Code | commit `4adf809`, plus the uncommitted changes `pyproject.toml`/`uv.lock` (CUDA torch index) and the two new configs. None of them affects prompts or scoring |
| Aliases | `data/aliases/*.json` from Wikidata (`kgfb aliases`) |

To reproduce:

```bash
uv run kgfb run configs/full_text_nothink.yaml
```

## Results: Hits@1 (strict)

Every model sees the same subgraph for a question in every condition. Only the serializer changes.
Subgraphs are oracle subgraphs: they always contain the answer path. The numbers therefore measure
how well a model *reads* a format, not retrieval quality.

### All three benchmarks pooled (n=300 per cell)

| model | no_kg | edge_list | natural_language | json | turtle |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.00 | **0.34** | 0.31 | **0.34** | 0.25 |
| Qwen3.5-2B | 0.07 | **0.54** | 0.50 | 0.51 | 0.51 |
| Gemma 4 E2B | 0.08 | **0.57** | 0.55 | 0.55 | 0.54 |

### Per benchmark (n=100 per cell)

| benchmark | model | no_kg | edge_list | natural_language | json | turtle |
| --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | Qwen3.5-0.8B | 0.00 | 0.29 | 0.29 | 0.29 | 0.26 |
| BioStrat-QA | Qwen3.5-2B | 0.13 | 0.57 | 0.58 | 0.59 | **0.68** |
| BioStrat-QA | Gemma 4 E2B | 0.17 | 0.67 | 0.62 | 0.61 | **0.68** |
| ChronoQG | Qwen3.5-0.8B | 0.00 | 0.23 | 0.20 | **0.28** | 0.21 |
| ChronoQG | Qwen3.5-2B | 0.01 | **0.38** | 0.33 | 0.34 | 0.31 |
| ChronoQG | Gemma 4 E2B | 0.03 | 0.44 | 0.43 | **0.46** | 0.40 |
| HiddenPathQA | Qwen3.5-0.8B | 0.00 | **0.51** | 0.43 | 0.46 | 0.29 |
| HiddenPathQA | Qwen3.5-2B | 0.06 | **0.67** | 0.58 | 0.61 | 0.55 |
| HiddenPathQA | Gemma 4 E2B | 0.04 | **0.61** | 0.59 | 0.58 | 0.55 |

The full table with F1, token counts and truncation rates is in the run's `summary.md`.

## Findings

1. **The facts help a lot.** Closed-book accuracy is 0.00–0.17 Hits@1. With the subgraph it is
   0.20–0.68, depending on the format. The benchmarks are newer than the models, and `no_kg` close
   to zero is consistent with no contamination of the question/answer pairs.
2. **Format matters most for the smallest model.** For Qwen3.5-0.8B, Turtle is the worst format:
   −22 points against `edge_list` on HiddenPathQA, −9 points pooled. The gap shrinks with size:
   −12 points (HiddenPathQA) for Qwen3.5-2B, and at most a few points for Gemma 4 E2B. This is a
   first data point for RQ1: the size of the format effect depends on the model.
3. **No single best format.** `edge_list` is the best or tied for best format in the pooled
   numbers for every model, and on HiddenPathQA. On BioStrat-QA, Turtle is the top format for the
   two larger models; on ChronoQG it is JSON for two of the three. These per-benchmark gaps are
   small at n=100. They still show why a single reported format can make one
   KG-LLM method look better than another (RQ4).
4. **How Turtle fails for the 0.8B model.** Most of its misses are wrong entities. The model returns
   the subject of a triple or a neighbouring node instead of the answer (`James_VI_and_I` for gout).
   It sometimes copies the IRI syntax (`ex:Esox | ex:species | …`). Scoring normalizes `ex:` and
   `_`, so the IRI syntax alone is not what costs points.
5. **Aliases change almost nothing.** Strict and alias Hits@1 differ by at most 0.06 (Gemma,
   `no_kg`, BioStrat-QA) and by 0.00–0.01 everywhere else. For these models and benchmarks,
   surface-form mismatch is not a major source of false negatives. Coverage limits this conclusion
   (see *Answer aliases: coverage and gains* below): on ChronoQG, half of the questions have no
   aliases and cannot gain from them at all. Most of the few gains are in `no_kg`.
6. **Cost differs a lot at equal facts.** Mean prompt tokens on ChronoQG (Qwen tokenizer):

   | no_kg | natural_language | edge_list | turtle | json |
   | --- | --- | --- | --- | --- |
   | 83 | 999 | 1204 | 1585 | 1969 |

   JSON costs about 1.6× the tokens of `edge_list` for the same facts and is not more accurate. An
   equal-token-budget comparison is not done yet.
7. **Qwen3.5-2B lists many answers.** On ChronoQG, 19–29% of its replies hit the 48-token limit
   (`truncated_rate`) while listing many entities. Examples: `Itamar Franco | Fernando Henrique
   Cardoso | Nilo Peçanha | …`, and `An Inconvenient Truth | Zooey Deschanel | …`. The first item is
   usually already wrong in these cases, so the limit is not what costs the points. The listing
   lowers F1, though.

## Answer aliases: coverage and gains

Aliases exist only for gold answers whose name matched a Wikidata label exactly (`kgfb aliases`).
Every question of the three slices has exactly one gold answer.

| benchmark | questions with aliases | aliases in total | aliases per covered question (mean / max) | predictions gained (strict 0 → alias 1) |
| --- | --- | --- | --- | --- |
| BioStrat-QA | 75 / 100 | 427 | 5.7 / 77 | 8 / 1500 |
| ChronoQG | 49 / 100 | 117 | 2.4 / 12 | 5 / 1500 |
| HiddenPathQA | 79 / 100 | 344 | 4.4 / 21 | 2 / 1500 |
| **all** | **203 / 300** | **888** | 4.4 / 77 | **15 / 4500** |

Where the 15 gained predictions are:

| condition | gained | of which |
| --- | --- | --- |
| `no_kg` | 11 | Gemma 4 E2B on BioStrat-QA: 6; one each for the other model × benchmark cells |
| `edge_list` | 1 | Qwen3.5-2B, BioStrat-QA |
| `natural_language` | 1 | Qwen3.5-2B, ChronoQG |
| `turtle` | 1 | Gemma 4 E2B, ChronoQG |
| `json` | 0 | – |

With the facts in the prompt, the models copy the answer's name from the context, so aliases almost
never matter for the formats (3 of 3600 predictions). Without facts (`no_kg`) the models answer from
memory and use other names more often. This is also the condition where Gemma's 0.17 → 0.23 on
BioStrat-QA comes from.

## Caveats

- **n=100 per benchmark, one seed, greedy decoding.** Gaps of a few points are within noise; only
  the large Turtle gaps of the 0.8B model stand out.
- **The triple order is confounded with format.** With `triple_order: as_built`, JSON and Turtle
  present triples grouped by subject, while `edge_list` and `natural_language` keep the built
  (shuffled) order. Part of the Turtle and JSON differences may come from order, not syntax.
  `configs/ordering.yaml` (`grouped_by_subject` for every format) separates the two.
- **Oracle subgraphs.** Every subgraph contains the answer path, so these numbers are upper bounds
  for reading, not end-to-end KGQA accuracy.
- **Chat template date.** Every prompt uses the same fixed date in the chat template (`26 Jul 2024`,
  recorded in the manifest), so results do not depend on the day of the run. Whether that date
  affects ChronoQG answers (questions about time) was not checked.
- **Hardware.** float16 on the GPU. A CPU check on 15 questions of Qwen3.5-0.8B gave identical
  Hits@1 per condition, but the two are not guaranteed to match bit for bit. Do not mix devices in
  one run.

## Not covered by this run

- **Thinking mode.** A trial run on 15 questions (Qwen3.5-0.8B with thinking, 23 generations
  before it was stopped) hit `thinking_max_new_tokens=1024` in 22 of 23 cases. The reasoning looped
  under greedy decoding, repeating the same facts, so the reply was empty. Thinking runs need a
  larger budget and/or a guard against loops before they produce usable numbers. One generation
  took 35–140 s on the laptop GPU, so a full thinking run is a matter of days.
- **`kg_embedding`.** The encoders are not trained yet (`kgfb train-kge configs/kge.yaml`).

## Next steps

1. Commit `pyproject.toml`, `uv.lock` and the configs, so the run's code state is reproducible.
2. ~~Run `configs/ordering.yaml` to separate format from triple order (RQ2).~~ Done:
   [results-2026-12-07-triple-order.md](results-2026-12-07-triple-order.md).
3. Fix the thinking setup, then rerun with thinking.
4. Train `kg_embedding` encoders (RQ3).
