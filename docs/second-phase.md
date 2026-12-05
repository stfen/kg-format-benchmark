# Second phase: new models, reasoning, answer aliases, KG embeddings, new benchmarks

What the second phase adds on top of the port described in
[project-migration-from-poc.md](project-migration-from-poc.md), why, and what is still unverified.

> **Status:** written without running any model, download or test (no compute was available).
> `ruff` and `pyrefly` pass. Before trusting results, run `uv run pytest`, then `configs/smoke.yaml`,
> then a `--limit 1` run of each new path (thinking, `kg_embedding`); see *Unverified* below.

## 1. Models released before the benchmarks (contamination)

A model that saw a benchmark's questions during training answers from memory, so a format can look
better or worse than it is. The rule is now enforced by the config: **every benchmark of a run must be
released after every model of the run.**

- `Benchmark.released` (preprint date) for each benchmark; `llm/catalog.py` (`KNOWN_MODELS`) holds the
  release date and thinking support of known models; other models need `released:` in the config.
- `RunConfig` rejects a model with an unknown release date and any benchmark that is not newer than a
  model, listing every problem.

| Model | Released | | Benchmark | Released |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B / 2B / 4B | 2026-03-02 | | ChronoQG | 2026-07 |
| Gemma 4 E2B / E4B | 2026-04-02 | | BioStrat-QA | 2026-08 |
| | | | HiddenPathQA | 2026-11-09 |

The question and gold answers of all three benchmarks were published after both model families. The
underlying facts (Wikidata, PrimeKG) are older and may be known to the models. That is what the `no_kg`
baseline measures, and it is reported next to every format.

Benchmarks considered and not added: GTSQA (arXiv 2511, older than the models), BioGraphletQA (arXiv
2604, long free-text answers that string matching cannot score), HOME-KGQA (multimodal), GLOW-Bench
(includes multiple choice). No newer open-answer KGQA benchmark with pre-extracted subgraphs was found.

## 2. Open answers only

LatamQA-Cine (4-option multiple choice) is **disabled, not removed**. It is no longer built by
`kgfb slices` or used in the configs, but it still works when named (`--benchmarks LatamQA-Cine`, or
in a config). Picking a letter from four options measures recognition, not naming the answer entity,
and its chance level (25%) is not comparable with open answers.

## 3. New models, with and without reasoning

Defaults: `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `google/gemma-4-E2B-it` (small enough for a laptop).

- `thinking: true` on a model switches the chat template's reasoning mode on (`enable_thinking=True`);
  otherwise `enable_thinking=False` is passed explicitly, since some models (Qwen3.5-4B/9B) think by
  default. The same Hub model can appear twice, with and without thinking; its key in results is
  `<hub id>+thinking`, and its run-folder alias gets `-think`.
- Thinking models get `generation.thinking_max_new_tokens` (default 1024) instead of `max_new_tokens`.
- Replies are decoded with special tokens kept, then split into reasoning and answer
  (`llm/reasoning.py`: Qwen `<think>…</think>`, Gemma 4 `<|channel>thought…<channel|>`). Only the
  answer is scored. `reasoning` and `reasoning_tokens` are stored in every prediction. A reply cut off
  while thinking has an empty answer: a parse failure that also shows in `truncated_rate`.
- Decoding stays greedy in both modes, to keep the "only the representation changes" rule. Model
  authors recommend sampling for thinking mode, because greedy thinking can loop. Watch `truncated_rate`.
- `generation.dtype` (`auto | float32 | bfloat16 | float16`) lets Gemma 4 E2B (5.1B parameters with
  its per-layer embeddings) fit in CPU memory as bfloat16.

## 4. Answer aliases (synonyms)

String matching scored `USA` wrong against the gold `United States`. Audits of KGQA datasets report
this as a major source of false negatives. Now:

- `kgfb aliases` matches every gold answer to the Wikidata item whose English **label** is exactly that
  name (alias matches are skipped; for ambiguous labels Wikidata's top-ranked item is taken), and saves
  the item's label and English aliases to `data/aliases/<benchmark>.json`. These files are separate
  from the slices, so slice checksums do not change. They are small, can be reviewed and corrected by
  hand, and can be committed.
- Per question, an alias is **dropped** if it is shorter than 2 characters or names another entity of
  that question's subgraph (or another gold answer). Otherwise the model would be rewarded for
  returning a given fact that is not the answer.
- Every prediction gets `hits_at_1` / `f1` (strict, as before) **and** `hits_at_1_alias` / `f1_alias`
  (aliases accepted; several names of one answer count once). The run summary has a grid for each.
  The gap between them is itself a result: how much of a format's score depends on surface form.
- BioStrat-QA answers (PrimeKG names: genes, drugs, diseases) are matched through Wikidata labels too.
  Coverage is lower there, and the files show which answers have no match (`"qid": null`).

## 5. KG embeddings as a representation (`kg_embedding`)

The same subgraph is given as vectors instead of text. This is a sixth condition next to the formats:

1. **TransE** (`kge/transe.py`, own implementation, no new dependency) is trained once over every
   triple of the evaluation and training slices. Times are not part of TransE.
2. A **soft-prompt encoder** (`kge/encoder.py`) maps each triple to 3 vectors (subject, relation,
   object) in the LLM's input-embedding space: frozen TransE vector → two-layer MLP, plus a learned role
   vector, rescaled to the average norm of the LLM's token embeddings. Temporal facts get a 4th vector
   from sinusoidal features of their start/end years.
3. The encoder is **trained per LLM with the LLM frozen** (`kge/training.py`). The prompt is exactly
   the experiment prompt for the `kg_embedding` condition. The loss is the cross-entropy of the gold
   reply (`answer 1 | answer 2` + end token). Training questions come from
   `kgfb slices --split train`, sampled with another seed and never overlapping the evaluation slices.
4. At run time the facts block of the prompt holds a placeholder (`<kg-embeddings>`). The backend
   tokenizes the text around it and splices the soft vectors in (`llm/soft_prompt.py`). Everything
   else (instructions, question, answer instruction, scoring) is identical to the text formats.

Details and caveats:

- The encoder only learns *which* entity a vector stands for through TransE, never through its name,
  so to answer, the model must map vectors to entity names it can write. Expect `kg_embedding` to be far
  below the text formats with small training budgets. RQ3's comparison partner (text fine-tuned
  with the same budget) is not implemented yet.
- Gemma 4 computes per-layer embeddings from token ids. For soft positions they come from the padding
  id, as `transformers` does for image tokens. `generate()` cannot pass these, so `kg_embedding` uses a
  hand-written greedy loop with a KV cache (same argmax rule as `generate(do_sample=False)`).
- `prompt_tokens` includes the soft vectors and `soft_tokens` counts them, for equal-token-budget
  comparisons (3–4 vectors per triple vs. ~10–20 text tokens).
- Encoders are trained without thinking and reused as they are for `+thinking` runs.
- `triple_order` must be the same at training and run time (`configs/kge.yaml`).

## 6. Fixed bugs from the "Known, not fixed" list

| Issue | Fix | Effect on results |
| --- | --- | --- |
| `relation_label` cut free-text relations at the last `.` | Only dotted ids of the form `word.word…` are cut | Changes 4 LatamQA triples (disabled benchmark); none of the open benchmarks |
| Turtle IRIs collided (`Hooker's` and `Hooker s` → `ex:Hooker_s`) | Lossless local names: space → `_`, Turtle-escapable characters (including `_`) get a backslash (`ex:Hooker\'s`, `ex:snake\_case`), others are percent-encoded | Turtle text changes for names with punctuation; scoring still normalizes `ex:Hooker\'s` to `hooker s` |
| JSON/Turtle grouping changed fact order as well as format | New `triple_order: grouped_by_subject` gives every format (and `kg_embedding`) the grouped order; `configs/ordering.yaml` | Default `as_built` keeps old prompts identical |
| Comma-separated replies (`Syria, Algeria`) read as one answer | Without the `\|` separator, a reply is split on commas unless the whole reply is a gold answer or alias (`Washington, D.C.` stays whole) | Can raise scores of replies that ignored the separator |
| No answer aliases | Section 4 | New `*_alias` scores; strict scores unchanged |
| BioStrat stratification assumed hops numbered from 1 | The remainder goes to the lowest hop counts by rank | Same slice for the current data |
| README linked a missing `docs/hiddenpathqa-open-answer.md` | Written | – |

Still open (by design or needing data): `natural_language` is a naive template; lowercase option
letters (multiple choice only); evidence never cut above 40 triples; no label audit; no partial
matching; token counts include each model's chat template.

## Unverified (run these first)

1. `uv run pytest` — tests were updated and added but not executed.
2. `uv run kgfb run configs/smoke.yaml` — first real load of Qwen3.5 through `AutoModelForCausalLM`
   (`Qwen3_5ForCausalLM`).
3. One `+thinking` question per model family: check that `reasoning` and the reply are split correctly
   (Gemma 4's thought-channel tokens in particular).
4. `kgfb train-kge` with a tiny config (`encoder.epochs: 1`, a few training questions), then one
   `kg_embedding` question for Qwen3.5 and for Gemma 4. These exercise the per-layer-input path.
5. `kgfb aliases` on one benchmark: look through the JSON for wrong matches.
