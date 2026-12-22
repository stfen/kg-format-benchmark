# Noise audit

How much noise the phase-3 setup adds to each question's context, and how noisy the benchmarks' own contexts are.

## Method

- **Input:** the committed slices (`data/slices/*.jsonl`, 100 questions per benchmark) and the raw benchmark files
  under `data/raw/`. Every number is a mean over the 3 subgraph seeds (D4) × 100 questions, unless a column says
  median.
- **Noise** = distractor triples (D5). E = evidence, D = distractors, S = E ∪ D (what the model sees).
- **Nearby** distractors touch an evidence entity; **fallback** ones are random safe triples from the benchmark's
  pool. A distractor **names** an answer or topic entity if its head or tail equals one after the scorer's
  normalization. The safety rule forbids sharing `(head, relation)` or `(relation, tail)` with evidence, not naming
  the same entity through another relation.
- **Tokens:** the full prompt (instructions, question, facts) with the chat template applied and thinking off, in
  the order of the noise configs (`grouped_by_subject`, D16), counted with one reference tokenizer
  (`Qwen/Qwen3.5-0.8B`). "Evidence only" is the `r0` variant of the same question and seed.
- **Regenerate:** `uv run kgfb noise-audit` rewrites only the block between the markers below. Two runs give
  byte-identical output. The prose numbers were taken from the tables on 2026-12-22; recheck them after the slices
  or a format change.

## Findings

**Size and noise share at `fill_to_40`.** BioStrat-QA and HiddenPathQA have tiny evidence (\|E\| ≈ hop count: means
2.1 and 3.6), so `fill_to_40` makes 91–95% of the triples noise, with a median \|D\|/\|E\| of 19 and 12.3. That is
*more* noise than `r8`. The share falls with hops (Bio 97.4% → 92.0%, HPQA 95.0% → 85.0%). ChronoQG's evidence is
much larger (mean 12.4, up to 35, 3-hop mean 23.5), so `fill_to_40` gives only 69.0% noise overall and 41.2% at 3
hops, where the median \|D\|/\|E\| is 0.8. "fill_to_40" therefore is not one noise level: it is about `r12`–`r19`
for Bio and HPQA and about `r3` for ChronoQG (below `r1` for its 3-hop questions).

**What the distractors are.** Nearby distractors are 26.4% (Bio), 48.7% (HPQA) and 33.8% (ChronoQG) of all
distractors; the rest are fallback. Bio 1-hop questions get almost only fallback (88.9%), ChronoQG 3-hop almost only
nearby (84.8%): in Bio and ChronoQG, multi-hop questions also get more on-topic noise (not so in HPQA). A gold
answer is named by 5–7% of the distractors, but 45.0% / 78.0% / 31.3% of the variants (Bio / HPQA / ChronoQG) have
at least one such distractor; a topic entity is named in 58.7% / 93.0% / 37.0% of the variants. A wrong answer
copied from the context is therefore possible in most HPQA variants (relevant to D6's `context_entity` class).
Distractor relations appear in the evidence for 23.6% (Bio) and 32.9% (ChronoQG) of distractors but only 4.2% for
HPQA, whose Wikidata relations are very diverse; HPQA's noise may be easier to skip by relation name.

**Noise in the prompt.** Because the instructions and the question are fixed, the noise token share is lower than
the triple share: 74–83% for Bio, 74–79% for HPQA, 62–67% for ChronoQG. Formats differ in cost per distractor: JSON
needs 1.7× (HPQA), 1.9× (Bio) and 2.2× (ChronoQG) the tokens of `natural_language_naive` per distractor, Turtle
1.6–1.7×, `edge_list` 1.2–1.4×. ChronoQG facts carry validity years, so a distractor costs 22–48 tokens there against
11–22 elsewhere; its `fill_to_40` prompts are the longest (1.0k–2.0k tokens). The format ranking by noise token share
follows the cost per distractor: JSON has the largest share in every benchmark, `natural_language_naive` the smallest.
The templated `natural_language` (D7) costs more than the naive one (12–24 tokens per distractor; for BioStrat-QA,
whose neutral "One of … and … is … the other." sentences are long, 17.3, more than `edge_list`).

**Benchmarks' own contexts.**

- *HiddenPathQA* ships every candidate path of a question (`question_graphs.jsonl`): a median of 1,187 unique
  triples (565–2,629), of which the gold path is 2–6. Its native noise share is 99.7% (99.4% after the slice
  builder's cleaning filter), i.e. \|D\|/\|E\| ≈ 300, and a median of 3 non-gold triples name a gold answer. Our
  `fill_to_40` (91.0%) and `r8` (88.9%) are far cleaner than what the benchmark itself offers.
- *ChronoQG* ships a support subgraph that *is* our evidence. Its `space_search_process` shows which facts the
  filter and expansion steps use; the others are candidates the temporal constraints rule out. On average 5.6 of
  12.4 evidence facts are needed, so 55.9% of the evidence is already noise (26.4% at 3 hops, 56–64% at 1–2 hops).
  Counting it, the effective noise share at `fill_to_40` is 86.0%, close to Bio and HPQA. The needed count is an
  upper bound (a fact used by one step may be dropped by a later one), so this share is a lower bound. These
  candidates almost never name the answer (mean 0.0–0.1). Consequence: ChronoQG's `r0` is not noise-free; its
  noise curve starts at about 56% (at least), not 0%.
- *BioStrat-QA* ships only the reference path, so it has no native noise.
- *RoG `graph` fields* (WebQSP, CWQ) were not measured: those benchmarks are not in the active set (no contamination
  rule) and are not downloaded.

**D15.** 10 ChronoQG questions (evidence of 26–35 triples) need more than the 200-triple pool at `r8` and get the
whole pool instead (a real \|D\|/\|E\| of at most 200/35 to 200/26, i.e. 5.7–7.7); this lowers ChronoQG's mean
`r8` share from 88.9% to 88.7%. T10 marks them as capped.

## Recommendation on the D5 levels

The ratio levels r ∈ {0, 0.5, 1, 2, 4, 8} give a log-spaced ladder of noise shares (0%, ~33%, 50%, 67%, 80%, 89%;
`r0.5` is lower for 1-triple evidence because of rounding) and mean the same for every benchmark, which `fill_to_40`
does not. They cover the range from evidence-only to the main grid for ChronoQG (`fill_to_40` ≈ `r3`, between `r2`
and `r4`). For BioStrat-QA and HiddenPathQA, `fill_to_40` (≈ `r19` and `r12`) lies *beyond* `r8`, so the main grid
is the noisiest point of those curves; report it at its real \|D\|/\|E\| next to the ratio levels instead of as a
separate category. The realistic range, judged by HiddenPathQA's shipped candidate paths (\|D\|/\|E\| ≈ 300, about
18k tokens of facts in `edge_list`), is out of reach for the 200-triple pool and for prompts sized for small models
(1–2k tokens today, plus 4,096 thinking tokens), so no level can match it. The noise studied here is moderate,
oracle-retrieval noise: a lower bound of what a real retriever passes on. Recommendation: **keep D5 unchanged.** An
`r16` level would close the gap to `fill_to_40` for Bio and HPQA (a full 200-triple pool suffices for \|E\| ≤ 12)
but not for ChronoQG; it is listed as an open question, not added.

## Tables

<!-- noise-audit:begin -->

### Size and noise share at `fill_to_40`

| benchmark | hops | questions | mean \|E\| | \|E\| range | mean \|D\| | mean \|D\|/\|S\| | median \|D\|/\|E\| |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | 1 | 34 | 1.1 | 1-2 | 38.9 | 97.4% | 39.0 |
| BioStrat-QA | 2 | 33 | 2.1 | 2-3 | 37.9 | 94.7% | 19.0 |
| BioStrat-QA | 3 | 33 | 3.2 | 3-4 | 36.8 | 92.0% | 12.3 |
| BioStrat-QA | all | 100 | 2.1 | 1-4 | 37.9 | 94.7% | 19.0 |
| HiddenPathQA | 2 | 12 | 2.0 | 2-2 | 38.0 | 95.0% | 19.0 |
| HiddenPathQA | 3 | 45 | 3.0 | 3-3 | 37.0 | 92.5% | 12.3 |
| HiddenPathQA | 4 | 15 | 4.0 | 4-4 | 36.0 | 90.0% | 9.0 |
| HiddenPathQA | 5 | 25 | 5.0 | 5-5 | 35.0 | 87.5% | 7.0 |
| HiddenPathQA | 6 | 3 | 6.0 | 6-6 | 34.0 | 85.0% | 5.7 |
| HiddenPathQA | all | 100 | 3.6 | 2-6 | 36.4 | 91.0% | 12.3 |
| ChronoQG | 1 | 44 | 8.8 | 5-34 | 31.2 | 78.1% | 5.7 |
| ChronoQG | 2 | 44 | 13.0 | 6-31 | 27.0 | 67.4% | 2.3 |
| ChronoQG | 3 | 12 | 23.5 | 10-35 | 16.5 | 41.2% | 0.8 |
| ChronoQG | all | 100 | 12.4 | 5-35 | 27.6 | 69.0% | 3.0 |

### What the distractors are at `fill_to_40`

| benchmark | hops | nearby | fallback | name an answer | variants (answer) | name a topic entity | variants (topic) | relation in evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | 1 | 11.1% | 88.9% | 4.5% | 47.1% | 6.6% | 52.9% | 8.2% |
| BioStrat-QA | 2 | 35.2% | 64.8% | 5.5% | 51.5% | 5.5% | 58.6% | 22.8% |
| BioStrat-QA | 3 | 34.0% | 66.0% | 5.3% | 36.4% | 6.1% | 64.6% | 41.2% |
| BioStrat-QA | all | 26.4% | 73.6% | 5.1% | 45.0% | 6.1% | 58.7% | 23.6% |
| HiddenPathQA | 2 | 26.1% | 73.9% | 8.3% | 100.0% | 13.8% | 83.3% | 2.2% |
| HiddenPathQA | 3 | 53.7% | 46.3% | 9.7% | 95.6% | 21.1% | 95.6% | 2.9% |
| HiddenPathQA | 4 | 46.1% | 53.9% | 3.3% | 40.0% | 16.5% | 100.0% | 6.0% |
| HiddenPathQA | 5 | 55.1% | 44.9% | 3.5% | 68.0% | 14.7% | 96.0% | 7.1% |
| HiddenPathQA | 6 | 26.5% | 73.5% | 0.0% | 0.0% | 4.9% | 33.3% | 0.0% |
| HiddenPathQA | all | 48.7% | 51.3% | 6.8% | 78.0% | 17.5% | 93.0% | 4.2% |
| ChronoQG | 1 | 21.7% | 78.3% | 1.7% | 26.5% | 7.5% | 34.1% | 23.1% |
| ChronoQG | 2 | 39.4% | 60.6% | 9.3% | 37.1% | 10.5% | 42.4% | 41.5% |
| ChronoQG | 3 | 84.8% | 15.2% | 4.0% | 27.8% | 3.7% | 27.8% | 49.5% |
| ChronoQG | all | 33.8% | 66.2% | 5.1% | 31.3% | 8.5% | 37.0% | 32.9% |

### Noise share at the D5 levels

| benchmark | r0 | r0.5 | r1 | r2 | r4 | r8 | fill_to_40 | short at r8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | 0.0% | 24.7% | 50.0% | 66.7% | 80.0% | 88.9% | 94.7% | 0 |
| HiddenPathQA | 0.0% | 35.1% | 50.0% | 66.7% | 80.0% | 88.9% | 91.0% | 0 |
| ChronoQG | 0.0% | 32.8% | 50.0% | 66.7% | 80.0% | 88.7% | 69.0% | 10 |

### Noise in the prompt at `fill_to_40` (tokenizer `Qwen/Qwen3.5-0.8B`)

| benchmark | format | mean prompt tokens | evidence only | noise tokens | noise token share | tokens per distractor |
| --- | --- | --- | --- | --- | --- | --- |
| BioStrat-QA | edge_list | 731.4 | 154.0 | 577.4 | 78.9% | 15.2 |
| BioStrat-QA | natural_language_naive | 574.9 | 138.5 | 436.4 | 75.8% | 11.5 |
| BioStrat-QA | natural_language | 806.8 | 150.6 | 656.2 | 81.3% | 17.3 |
| BioStrat-QA | json | 983.9 | 164.1 | 819.8 | 83.1% | 21.6 |
| BioStrat-QA | turtle | 884.2 | 166.7 | 717.5 | 80.9% | 18.9 |
| HiddenPathQA | edge_list | 682.8 | 155.5 | 527.3 | 77.2% | 14.5 |
| HiddenPathQA | natural_language_naive | 518.2 | 133.5 | 384.7 | 74.1% | 10.6 |
| HiddenPathQA | natural_language | 590.7 | 141.9 | 448.8 | 75.9% | 12.3 |
| HiddenPathQA | json | 822.9 | 176.7 | 646.3 | 78.5% | 17.8 |
| HiddenPathQA | turtle | 783.9 | 177.7 | 606.2 | 77.3% | 16.7 |
| ChronoQG | edge_list | 1203.4 | 446.4 | 757.0 | 62.7% | 27.4 |
| ChronoQG | natural_language_naive | 998.2 | 377.7 | 620.5 | 61.9% | 22.5 |
| ChronoQG | natural_language | 1059.5 | 394.1 | 665.4 | 62.4% | 24.1 |
| ChronoQG | json | 1968.6 | 633.6 | 1335.0 | 66.9% | 48.4 |
| ChronoQG | turtle | 1585.6 | 513.6 | 1072.0 | 66.4% | 38.9 |

### HiddenPathQA: the shipped candidate paths

| hops | questions | median triples | triples range | mean needed | mean noise share | after cleaning | median naming an answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 12 | 1087.5 | 565-2279 | 2.0 | 99.8% | 99.7% | 5.5 |
| 3 | 45 | 1064.0 | 577-2629 | 3.0 | 99.7% | 99.5% | 3.0 |
| 4 | 15 | 1199.0 | 640-1839 | 4.0 | 99.6% | 99.3% | 1.0 |
| 5 | 25 | 1379.0 | 660-1709 | 5.0 | 99.6% | 99.3% | 2.0 |
| 6 | 3 | 968.0 | 943-1114 | 6.0 | 99.4% | 98.9% | 0.0 |
| all | 100 | 1187.0 | 565-2629 | 3.6 | 99.7% | 99.4% | 3.0 |

### ChronoQG: ruled-out candidates inside the evidence

| hops | questions | mean \|E\| | mean needed | noise inside E | candidates naming the answer | noise share at fill_to_40, counting it |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 44 | 8.8 | 3.4 | 56.3% | 0.1 | 91.5% |
| 2 | 44 | 13.0 | 4.8 | 63.6% | 0.0 | 88.0% |
| 3 | 12 | 23.5 | 16.5 | 26.4% | 0.0 | 58.8% |
| all | 100 | 12.4 | 5.6 | 55.9% | 0.0 | 86.0% |

<!-- noise-audit:end -->
