# Results: format vs triple order (2026-12-07)

The first run ([results-2026-12-07-text-formats-nothink.md](results-2026-12-07-text-formats-nothink.md))
mixed two factors. JSON and Turtle group the triples by subject. `edge_list` and `natural_language`
keep the built (shuffled) order. This run gives **every format the same subject-grouped order**, so
the remaining differences between formats come from syntax alone (RQ2: order × format).

> **Status:** one run with greedy decoding and n=100 per benchmark. The p-values below come from
> exact McNemar tests on paired questions, **without** multiple-comparison correction. With Holm
> correction over the 24 order comparisons, none stays below 0.05. Read the results as direction,
> not proof.

## Setup

| | |
| --- | --- |
| Run folder | `runs/2026-12-07_1619_ordering_bio-hpqa-chrono_300q_qwen0.8b-qwen2b-gemma2b_all` (git-ignored) |
| Config | [`configs/ordering.yaml`](../configs/ordering.yaml) (`triple_order: grouped_by_subject`) |
| Compared with | `runs/2026-12-07_0954_full_text_nothink_…` (`triple_order: as_built`) |
| Benchmarks | BioStrat-QA, HiddenPathQA, ChronoQG: the same 100-question slices (sha256 identical in both manifests) |
| Models | `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `google/gemma-4-E2B-it`, revisions as in the first run, `enable_thinking=False` |
| Conditions | `no_kg`, `edge_list`, `natural_language`, `json`, `turtle` |
| Decoding | greedy, `max_new_tokens=48`, `dtype: auto` (float16 on GPU), same hardware as the first run |
| Size | 4500 generations, 0 errors, about 80 min |
| Code | commit `765515b`, plus an uncommitted edit to `configs/ordering.yaml` (models and comments only) |

To reproduce:

```bash
uv run kgfb run configs/ordering.yaml
```

**Sanity check.** JSON and Turtle already group by subject, so they should not change, and `no_kg` has no
facts. In all 2700 of those generations, the reply is identical across the two runs. Prompt token counts
are identical for every condition. Only `edge_list` and `natural_language` changed, and only through order.

## Results: Hits@1 (strict)

### Pooled over the three benchmarks (n=300 per cell)

| model | order | no_kg | edge_list | natural_language | json | turtle |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | as_built | 0.00 | **0.34** | 0.31 | **0.34** | 0.25 |
| Qwen3.5-0.8B | grouped | 0.00 | 0.29 | 0.29 | **0.34** | 0.25 |
| Qwen3.5-2B | as_built | 0.07 | **0.54** | 0.50 | 0.51 | 0.51 |
| Qwen3.5-2B | grouped | 0.07 | **0.54** | **0.54** | 0.51 | 0.51 |
| Gemma 4 E2B | as_built | 0.08 | **0.57** | 0.55 | 0.55 | 0.54 |
| Gemma 4 E2B | grouped | 0.08 | **0.59** | 0.57 | 0.55 | 0.54 |

### Effect of grouping on the two formats that changed

Delta = grouped − as_built (Hits@1). "Discordant" = questions right only under as_built / right only
under grouped. p = exact McNemar, uncorrected.

| benchmark | model | edge_list Δ | discordant | p | natural_language Δ | discordant | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | Qwen3.5-0.8B | −0.02 | 3 / 1 | 0.63 | +0.01 | 2 / 3 | 1.00 |
| BioStrat-QA | Qwen3.5-2B | +0.01 | 5 / 6 | 1.00 | +0.02 | 2 / 4 | 0.69 |
| BioStrat-QA | Gemma 4 E2B | +0.04 | 1 / 5 | 0.22 | +0.06 | 4 / 10 | 0.18 |
| ChronoQG | Qwen3.5-0.8B | −0.03 | 7 / 4 | 0.55 | −0.03 | 6 / 3 | 0.51 |
| ChronoQG | Qwen3.5-2B | +0.04 | 0 / 4 | 0.13 | **+0.08** | 0 / 8 | 0.008 |
| ChronoQG | Gemma 4 E2B | −0.01 | 10 / 9 | 1.00 | +0.01 | 5 / 6 | 1.00 |
| HiddenPathQA | Qwen3.5-0.8B | **−0.10** | 11 / 1 | 0.006 | −0.02 | 8 / 6 | 0.79 |
| HiddenPathQA | Qwen3.5-2B | −0.05 | 7 / 2 | 0.18 | +0.02 | 5 / 7 | 0.77 |
| HiddenPathQA | Gemma 4 E2B | +0.02 | 3 / 5 | 0.73 | +0.01 | 3 / 4 | 1.00 |
| **pooled** | Qwen3.5-0.8B | **−0.05** | 21 / 6 | 0.006 | −0.01 | 16 / 12 | 0.57 |
| **pooled** | Qwen3.5-2B | 0.00 | 12 / 12 | 1.00 | **+0.04** | 7 / 19 | 0.029 |
| **pooled** | Gemma 4 E2B | +0.02 | 14 / 19 | 0.49 | +0.03 | 12 / 20 | 0.22 |

### Turtle − edge_list at the same order

| benchmark | model | as_built | p | grouped | p |
| --- | --- | --- | --- | --- | --- |
| HiddenPathQA | Qwen3.5-0.8B | **−0.22** | <0.001 | **−0.12** | 0.023 |
| HiddenPathQA | Qwen3.5-2B | −0.12 | 0.004 | −0.07 | 0.12 |
| HiddenPathQA | Gemma 4 E2B | −0.06 | 0.21 | −0.08 | 0.021 |
| BioStrat-QA | Qwen3.5-2B | +0.11 | 0.027 | +0.10 | 0.041 |
| ChronoQG | Qwen3.5-2B | −0.07 | 0.065 | −0.11 | 0.003 |
| pooled | Qwen3.5-0.8B | −0.09 | 0.002 | −0.04 | 0.18 |
| pooled | Qwen3.5-2B | −0.03 | 0.31 | −0.03 | 0.31 |
| pooled | Gemma 4 E2B | −0.03 | 0.28 | −0.05 | 0.054 |

## Findings

1. **Order matters about as much as syntax for the smallest model.** For Qwen3.5-0.8B, grouping by
   subject *lowers* `edge_list` by 5 points pooled and by 10 points on HiddenPathQA (11 questions lost,
   1 gained). This is a change of the same size as many of the format gaps in the first run, caused
   only by reordering the same lines of the same format.
2. **About half of the 0.8B Turtle gap was order, not syntax.** At equal order the Turtle gap on
   HiddenPathQA shrinks from −22 to −12 points, and pooled from −9 to −4 (no longer significant). The
   gap shrinks because `edge_list` gets worse under grouping, not because Turtle gets better. A −12 point
   Turtle penalty on HiddenPathQA remains, so syntax still costs the 0.8B model on that benchmark.
3. **The larger models gain slightly from grouping.** For Qwen3.5-2B, grouped `natural_language` gains
   4 points pooled (7 lost / 19 gained) and 8 points on ChronoQG (0 lost / 8 gained). Gemma 4 E2B gains
   2–3 points on both text formats, which is within noise. The direction of the order effect therefore
   depends on model size: grouping hurts the 0.8B model and helps the 2B models a little.
4. **Some format effects are syntax.** Turtle's advantage for Qwen3.5-2B on BioStrat-QA (+10 to +11 over
   `edge_list`) and its penalty on HiddenPathQA stay at equal order. These are not order effects.
5. **Rankings move with order (RQ4).** Pooled, for Qwen3.5-2B, `natural_language` goes from last
   (0.50) to tied first (0.54). For Qwen3.5-0.8B, `edge_list` goes from tied first to tied second, behind
   JSON. Only Gemma 4 E2B keeps the same pooled ranking. A paper that compares formats without fixing the
   order can report a ranking that comes partly from the order.

## Consequences for the experiments

- Format comparisons should be run at **equal order** (`grouped_by_subject`), or at least report the
  order used. With `as_built`, JSON/Turtle vs `edge_list`/`natural_language` compares two factors at once.
- Order is a factor of its own (RQ2) and should go into the mixed-effects model next to format, model and
  benchmark, not only be fixed.
- Shuffled vs grouped is only two of many orders. Evidence-first, evidence-last and several shuffle seeds
  would show how large the order variance is in comparison with the format effect.

## Caveats

- n=100 per benchmark, one seed, greedy decoding. Uncorrected p-values; none of the 24 order comparisons
  survives Holm correction. The largest single effect (0.8B, HiddenPathQA, `edge_list`, 11 vs 1) is the
  most robust one.
- `as_built` is one specific shuffle (seed 0). A different shuffle might give a different `as_built`
  score, so part of the effect may be this shuffle rather than "shuffled order" in general.
- Oracle subgraphs, as in the first run: the numbers measure reading, not retrieval.
- Only strict Hits@1 is reported here. Alias scores are in the run's `summary.md`. Both runs use the
  same `data/aliases/*.json` (built before either run), with the same coverage. Aliases do not affect
  the order comparison:

  | benchmark | questions with aliases | gained by aliases, as_built | gained by aliases, grouped |
  | --- | --- | --- | --- |
  | BioStrat-QA | 75 / 100 | 8 / 1500 | 8 / 1500 |
  | ChronoQG | 49 / 100 | 5 / 1500 | 4 / 1500 |
  | HiddenPathQA | 79 / 100 | 2 / 1500 | 2 / 1500 |

  In both runs, 11 of the gains are in `no_kg`. The single difference is one `natural_language`
  prediction of Qwen3.5-2B on ChronoQG, which unader grouping is already right in the strict score.
- The two runs ran at different times on the same GPU and code version for prompts and scoring. The
  identical replies for JSON, Turtle and `no_kg` show that the setup was deterministic between them.

## Next steps

1. Commit `configs/ordering.yaml` so the run's code state is clean.
2. Add more orders (several shuffle seeds, evidence first/last) to measure order variance.
3. Use the grouped order as the default for further format comparisons, or run both.
