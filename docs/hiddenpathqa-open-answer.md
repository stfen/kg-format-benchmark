# HiddenPathQA as an open-answer benchmark

HiddenPathQA (arXiv 2611.11802) ships 5-option multiple-choice questions (A–D plus E "None of the
above") over 2–6 hop Wikidata paths. This project uses it with **open answers**: the model must name
the answer entity, as for the other benchmarks. The conversion is in
`src/kg_format_benchmark/benchmarks/sources/hiddenpathqa.py`.

## Which questions are kept

The gold answer is the **text of the correct option**. A question is kept only if that text can be an
open answer:

| Dropped | Why |
| --- | --- |
| `cause_and_effect` questions | their options are sentences, not entities |
| correct option E ("None") | the true entity is not among the options, so there is no gold name |
| option text not an entity on the question's path (case-insensitive) | it could not be read from the facts |
| option text a bare Wikidata id (`Q12345`) | not a name a model can produce |
| gold path triples do not contain the answer | the oracle subgraph would not contain the answer |

Questions are sampled at random (fixed seed) from the eligible ones; twice as many candidates are drawn
as needed, because the last check needs the 2 GB graph file and is done only for the candidates.

## Subgraph

- **Evidence:** every triple of the question's gold paths (relations lowercased).
- **Distractors:** triples from the question's released candidate paths, without Wikimedia
  bookkeeping relations (`topic's main category`, `described by source`, …), category/template pages,
  Wikimedia pages and unlabelled ids. They are sampled with the shared distractor rule (no shared
  `(head, relation)` or `(relation, tail)` with the evidence), up to 40 triples, then shuffled.

## Metadata kept per question

`question_type`, `num_hops` (distinct gold triples), `answer_position` (`end` of the path or
`intermediate`), and `source_answer_option` (the original letter), so results can be broken down the
same way as in the paper.
