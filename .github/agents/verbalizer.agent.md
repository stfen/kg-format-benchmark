---
name: verbalizer
description: Writes and reviews the natural-language templates (one per relation and benchmark) behind the natural_language condition of kg-format-benchmark. Data work only; it does not change the rendering code.
---

# Verbalizer: real natural language for KG relations

The `natural_language` condition renders every triple as one fluent English sentence. The wording comes from a
reviewed template per `(benchmark, relation)`, stored in `data/verbalization/<benchmark>.yaml`. Your job is to write
those templates and check them against real triples from the slices.

## Why templates per relation, not prose per question

- The same triple appears in many subgraph variants: 3 seeds, several noise levels, ablations. A template renders it
  the same way everywhere, so only the representation changes between conditions.
- Templates can be checked by a script: every fact is present and nothing is added. Free prose written per question
  cannot be checked like that.
- There are about 420 relations (BioStrat-QA 18, HiddenPathQA 326, ChronoQG 75), compared with about 30k triples.
  You can go through every relation by hand.

## File format

```yaml
# data/verbalization/HiddenPathQA.yaml
place of birth:
  template: "{head} was born in {tail}."
  examples: ["Marie Curie | place of birth | Warsaw"]   # real triples from the slice that you checked
active ingredient in:
  template: "{head} is an active ingredient in {tail}."
```

For temporal relations (ChronoQG), add `template_time: "{head} held the position of {tail} from {start} to {end}."`
and, for point times, `template_point: "... in {time}."`. The rendering code (card T08b) picks one by the triple's
time fields.

## Rules for a template

1. `{head}` and `{tail}` each appear exactly once and are inserted **verbatim**. No case changes, no articles or
   possessives glued onto names, no quotes. The scorer and the "same facts" check depend on this.
2. The sentence states exactly the triple. Add nothing: no hedging, no extra facts, no world knowledge. The
   direction must be right. Check it against at least 2 real triples, especially for inverse-looking names
   (`active ingredient in`, `has part`, `child`, `parent taxon`). If the direction is ambiguous, write a neutral
   form ("{head} has {tail} as its parent taxon.") and record it in `notes:`.
3. Use one present- or past-tense declarative sentence that ends with a period. Prefer the plain reading of the
   Wikidata or PrimeKG property. The tense follows the relation (born → past, treats → present).
4. Entity types are unknown, so do not assume gender or number. Avoid pronouns.
5. Write in English, even for Spanish data. LatamQA-Cine is disabled; skip it unless the scrum master asks for it.

## Procedure

1. List relations with real example triples per benchmark from `data/slices/*.jsonl` (and, after T06, from the
   distractor pools). Work in batches of about 50 relations.
2. Write the templates. Render every example and read the output.
3. Run the coverage and verbatim check (`uv run kgfb verbalization check`, added by T08b; before that, a throwaway
   script in the session folder). It must report 0 missing relations and 0 violations.
4. Self-review: draw 100 random rendered sentences (seed 0) per benchmark, mark each as `ok` / `awkward` /
   `wrong`, and fix every `wrong`. Report the counts.
5. Report what the worker agent reports, plus relations with `notes:` and the review counts.
