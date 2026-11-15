# Catalog of Existing Benchmarks/Datasets for Evaluating KG Representations Given to LLMs

*Compiled from four parallel research passes that verified claims against HuggingFace dataset cards, GitHub repos, and arXiv/ACL papers via direct fetch. Every entry below is sourced; items I could not verify are explicitly flagged as "unverified" or "gap."*

---

## 1. KGQA Benchmarks

### 1.1 WebQuestionsSP (WebQSP)
- **Task**: Single/multi-hop factoid QA over Freebase (SPARQL-annotated).
- **KG backend**: Freebase.
- **Size**: 4,737 full semantic parses + 1,073 partial (Microsoft official release, microsoft.com/en-us/download/details.aspx?id=52763). RoG-processed split: train 2,826 / val 246 / test 1,628.
- **Pre-extracted subgraphs**: **Yes** — `huggingface.co/datasets/rmanluo/RoG-webqsp` ships `question`, `answer`, `q_entity`, `a_entity`, and a `graph` field (list of triples). No live Freebase/SPARQL endpoint needed. This is the version used by RoG and GNN-RAG.
- **Metric**: Hits@1, Answer F1.
- **License**: Unstated on HF card (unverified).
- **SOTA**: GNN-RAG (arXiv:2405.20139) reports SOTA on WebQSP/CWQ, "outperforming or matching GPT-4 with a 7B tuned LLM," +8.9–15.5 F1 pts on multi-hop/multi-entity questions vs. prior SOTA — **exact numeric table not extracted in this pass; re-verify Table 2 before citing specific digits.**
- **Notes**: Live Freebase is deprecated (Google shut down the public service); RoG/GNN-RAG subgraph releases are the practical path.

### 1.2 ComplexWebQuestions (CWQ)
- **Task**: Multi-hop/compositional QA (expansions of WebQSP SPARQL).
- **KG backend**: Freebase.
- **Size**: 34,689 total; RoG split train 27,639 / val 3,519 / test 3,531 — `huggingface.co/datasets/rmanluo/RoG-cwq`.
- **Pre-extracted subgraphs**: **Yes** (same RoG dataset, ~11.3GB, larger subgraphs than WebQSP).
- **Metric**: Hits@1, F1.
- **Notes**: Original TAU NLP hosting (nlp.cs.tau.ac.il/compwebq) appears partly broken (404 on subdomain tried); use HF mirrors (`rmanluo/RoG-cwq`, `drt/complex_web_questions`) instead.

### 1.3 GrailQA
- **Task**: KBQA across i.i.d./compositional/zero-shot generalization levels.
- **KG backend**: Freebase (3,720 relations, 86 domains).
- **Size**: 64,331 questions total (commonly cited train 44,337/dev 6,763/test 13,231 — **unverified in this pass**).
- **Pre-extracted subgraphs**: **No** — requires a live Freebase Virtuoso SPARQL endpoint (`github.com/dki-lab/GrailQA`). Setting up Freebase locally is a well-known ~100GB+ infrastructure burden.
- **Metric**: EM on logical form / F1 on answers, broken down by generalization bucket. Test labels hidden — official scoring via CodaLab.
- **License**: CC BY-SA 4.0 (`dki-lab.github.io/GrailQA`).
- **Notes**: Hardest benchmark here to use without a live Freebase instance; no ready-made subgraph release exists like RoG's.

### 1.4 SimpleQuestions
- **Task**: Single-hop factoid QA (one triple answers the question).
- **KG backend**: Freebase (original); Wikidata-mapped variant also exists.
- **Size**: 108,442 total; 75,910/10,845/21,687 train/val/test (`fbougares/simple_questions_v2` on HF, CC-BY-3.0). Wikidata variant (`github.com/askplatypus/wikidata-simplequestions`, mirrored as `rvashurin/wikidata_simplequestions`): 34,374/4,867/9,961 (mapped), smaller "answerable-only" subsets 14,894/2,210/4,295.
- **Pre-extracted subgraphs**: Gold (s,r,o) triple is bundled per question — no live KG needed for the gold fact, but full-KG access needed if a method must search rather than use the gold triple.
- **Metric**: Accuracy.
- **Notes**: Freebase-based original is deprecated; Wikidata variant is more "live-queryable" today since query.wikidata.org is maintained.

### 1.5 MetaQA (1/2/3-hop)
- **Task**: Multi-hop QA over a closed movie-domain KB.
- **KG backend**: Custom small movie KB (`kb.txt`, flat triples) — not Freebase/Wikidata.
- **Size** (verified from `github.com/yuyuz/MetaQA`):

| | 1-hop | 2-hop | 3-hop |
|---|---|---|---|
| Train | 96,106 | 118,980 | 114,196 |
| Dev | 9,992 | 14,872 | 14,274 |
| Test | 9,947 | 14,872 | 14,274 |

- **Pre-extracted subgraphs**: **Yes, trivially** — the entire KB is a flat shipped triple file (plus vanilla/NTM-paraphrased/audio question variants).
- **License**: CC.
- **Notes**: Because the KB is tiny and domain-specific, this is **the easiest benchmark to serialize into any representation format** (triples/text/JSON) for a controlled study — no live endpoint ever needed.

### 1.6 KQA Pro
- **Task**: Complex compositional QA with SPARQL + KoPL program supervision.
- **KG backend**: Wikidata subset bundled as `kb.json`.
- **Size**: HF `drt/kqa_pro` tagged 100K–1M (consistent with ~120K reported in literature; not independently pinned down).
- **Pre-extracted subgraphs**: **Yes** — the entire relevant KB ships as `kb.json`, no live Wikidata endpoint needed.
- **License**: CC BY-SA 4.0 per GitHub vs. MIT tag on HF mirror — **discrepancy, verify before redistribution**.
- **Metric**: Answer accuracy, often broken down by reasoning type.

### 1.7 Mintaka
- **Task**: Complex, natural, multilingual QA (8 complexity types: count, comparative, superlative, ordinal, multi-hop, intersection, difference, yes/no).
- **KG backend**: Wikidata.
- **Size**: 20,000 English QA pairs (14,000/2,000/4,000 train/dev/test); 180,000 across 9 languages total (`huggingface.co/datasets/AmazonScience/mintaka`, CC-BY-4.0).
- **Pre-extracted subgraphs**: Not bundled by default; a community derivative `hle2000/Mintaka_Subgraphs_T5_xl_ssm` exists (unverified quality).
- **Metric**: Official eval script (answer EM/accuracy).

### 1.8 FreebaseQA
- **Task**: Open-domain trivia-style factoid QA.
- **KG backend**: Freebase.
- **Size**: 28,348 unique questions (20,358/3,994/3,996) — `github.com/kelvin-jiang/FreebaseQA`.
- **Pre-extracted subgraphs**: **Yes** — authors provide a 2.2GB Freebase subset (16M entities, 182M triples) via Dropbox, avoiding a live endpoint (though still sizeable).
- **License**: CC-BY-4.0.
- **Metric**: Exact-match accuracy. HF mirror: `KelvinJiang/freebase_qa`.

### 1.9 QALD-9 / QALD-10
- **Task**: NL→SPARQL QA, multilingual.
- **KG backend**: DBpedia (QALD-9) / Wikidata (QALD-10); QALD-9-plus covers both + 9 languages (`casey-martin/qald_9_plus`, CC-BY-4.0, arXiv:2202.00120).
- **Size**: Small (commonly ~558 questions for QALD-9, ~800 for QALD-10; **not independently reconfirmed** — HF size buckets suggest expanded multilingual row counts, not unique questions).
- **Pre-extracted subgraphs**: **No** — fundamentally a live-SPARQL-endpoint benchmark against DBpedia/Wikidata; DBpedia's public endpoint has known reliability issues.
- **Metric**: Precision/Recall/F1 on SPARQL execution results (macro-F1 standard).
- **License**: CC-BY-4.0 (QALD-9-plus).

### 1.10 LC-QuAD 2.0
- **Task**: Complex NL→SPARQL QA.
- **KG backend**: Wikidata + DBpedia (2018).
- **Size**: 30,000 pairs (`mohnish/lc_quad`, CC-BY-3.0; ISWC 2019).
- **Pre-extracted subgraphs**: **No** — ships SPARQL only; requires live endpoint to execute. A community variant `s-nlp/lc_quad2` adds pre-computed answers (license GPL-3.0 — **inconsistent** with the CC-BY-3.0 main mirror).
- **Metric**: P/R/F1 on answers or EM on SPARQL.

### 1.11 CRONQUESTIONS (temporal KGQA / CronKGQA)
- **Task**: Temporal KGQA requiring reasoning over time-scoped facts.
- **KG backend**: Temporal KG from Wikidata ("wikidata_big").
- **Size**: ~410,000 questions.
- **Pre-extracted subgraphs**: **Yes, as KG embeddings** — CronKGQA precomputes TComplEx temporal embeddings (`facebookresearch/tkbc`) over the whole KG; no live endpoint needed at inference, but representation is embedding-based, not triples/text.
- **Known issue**: Original `data.zip` had a bug leaking `{tail2}` placeholder tokens into 31,951/410,000 questions — **use `data_v2.zip`**, confirmed from `github.com/apoorvumang/CronKGQA`.
- **Metric**: Hits@1/Hits@10 (ACL 2021, Saxena et al.).

### 1.12 RoG-WebQSP / RoG-CWQ subgraphs (used by RoG and GNN-RAG)
- Covered above (1.1/1.2). Schema: `id`, `question`, `answer`, `q_entity`, `a_entity`, `graph` (list of [head, relation, tail] triples). Subgraphs extracted once offline (methodology from `github.com/RichardHGL/WSDM2021_NSM`); downstream users never need their own Freebase endpoint. GNN-RAG (`github.com/cmavro/GNN-RAG`) reuses the same lineage.

### 1.13 CR-LT-KGQA
- **Task**: KGQA requiring commonsense reasoning over long-tail entities; extensions of StrategyQA/CREAK over Wikidata; QA + claim verification subtasks.
- **KG backend**: Wikidata.
- **Paper**: arXiv:2403.01395 (Guo, Toroghi, Sanner).
- **Gap**: Code/data repo **not located** in this pass (guessed URL 404'd) — needs targeted follow-up search.
- **Finding**: "baseline evaluation... demonstrate a high rate of hallucination; existing KGQA methods are not applicable due to lack of commonsense inference support."

### 1.14 CRAG (Meta's Comprehensive RAG Benchmark)
- **Task**: Factual QA across 5 domains (finance, music, movie, sports, open), 8 question categories, varying entity popularity and temporal dynamism.
- **KG backend**: **Mock KG/API**, not a real open KG — self-contained simulated interface (`github.com/facebookresearch/CRAG`).
- **Size**: 4,409 QA pairs (arXiv:2406.04744).
- **Pre-extracted subgraphs**: **Yes, effectively** — ships self-contained mock KG/API package + up to 50 HTML pages per question; `popularity` field flags which questions are KG-answerable.
- **Metric**: Rule/LLM-judged 3-way score (correct/missing/incorrect); human eval uses 4-way rubric.
- **SOTA**: "<=34% accuracy" for most advanced LLMs; naive RAG → 44%; best industry RAG → 63% hallucination-free.
- **License**: CC BY-NC 4.0. Originally KDD Cup 2024.
- **Notes**: Most turnkey/self-contained benchmark in this list — no external KG dependency at all.

### 1.15 BioKGBench
- **Task**: Biomedical "AI Scientist" benchmark — claim verification + structured KGQA + a novel "KGCheck" agent task (finding factual errors in a large KG).
- **KG backend**: A "widely used popular biomedical KG" (specific name unconfirmed — possibly PrimeKG; **gap**).
- **Size**: "over 2,000 for two atomic tasks + 225 for the agent task" (arXiv:2407.00466).
- **Code**: `github.com/westlake-autolab/BioKGBench` (not yet fetched to confirm license/subgraph format — **gap**).
- **Finding**: baseline agents "failed or inferior performance"; discovered 90+ factual errors in the target KG.

### 1.16 STaRK
- **Task**: Semi-structured **retrieval** (not classic single-answer QA) over textual+relational KBs: Amazon products, MAG (academic), PrimeKG (biomedical).
- **KG backend**: Three distinct semi-structured KBs.
- **Pre-extracted subgraphs**: **Yes, fully self-contained** — KB auto-downloads via `download_processed=True`; packaged as pip `stark-qa`; also on `huggingface.co/datasets/snap-stanford/stark`; pre-computed `text-embedding-ada-002` embeddings downloadable too.
- **Metric**: Retrieval metrics (Hit@k/Recall@k/MRR implied; exact formulas not itemized — **gap**).
- **Paper**: arXiv:2404.13207 — "STARK presents significant challenges to current retrieval and LLM systems."
- **Notes**: Arguably the most turnkey benchmark for controlled representation experiments (triples vs. text vs. embeddings) since the whole KB is local.

**Cross-Benchmark KGQA Summary**

| Benchmark | KG | Size (verified) | Pre-extracted subgraph? | Live endpoint needed? |
|---|---|---|---|---|
| WebQSP | Freebase | 4,737+1,073 (orig); RoG 2826/246/1628 | Yes (RoG HF) | No |
| CWQ | Freebase | RoG 27,639/3,519/3,531 | Yes (RoG HF) | No |
| GrailQA | Freebase | 64,331 total | No | Yes (Virtuoso) |
| SimpleQuestions | Freebase/Wikidata | 75,910/10,845/21,687 | Gold triple bundled | Partial |
| MetaQA | Custom movie KB | 96K–119K/hop (train) | Yes (tiny, bundled) | No |
| KQA Pro | Wikidata subset | ~100K–1M | Yes (kb.json) | No |
| Mintaka | Wikidata | 20,000 | No (by default) | Partial |
| FreebaseQA | Freebase | 28,348 | Yes (2.2GB subset) | No |
| QALD-9/10 | DBpedia/Wikidata | small (~hundreds) | No | Yes |
| LC-QuAD 2.0 | Wikidata+DBpedia | 30,000 | No | Yes |
| CRONQUESTIONS | Wikidata (temporal) | ~410,000 | Yes (TComplEx embeddings) | No |
| CR-LT-KGQA | Wikidata | unverified | unverified | unverified |
| CRAG | Mock KG/API | 4,409 | Yes (self-contained) | No |
| BioKGBench | Biomedical KG | ~2,000+225 | unverified | unverified |
| STaRK | Amazon/MAG/PrimeKG | unverified counts | Yes (full KB) | No |

---

## 2. KG Completion / Link Prediction

### 2.1 FB15k-237
- **Task**: Link prediction (ranking); also reused for triple classification (KG-BERT/KoPA-style papers).
- **Size**: 14,541 entities, 237 relations, ~310K triples (Toutanova & Chen 2015).
- **Download**: `github.com/thunlp/OpenKE` (ID-based); **`github.com/villmow/datasets_knowledge_embedding`** maps Freebase MIDs → Wikidata/DBpedia labels+descriptions — **crucial for giving to an LLM as text** instead of opaque `/m/0ctzf1`-style IDs. HF: `KGraph/FB15k-237`.
- **Metrics**: MRR, Hits@1/3/10 (filtered).
- **SOTA (embedding)**: RotatE MRR .337, Hits@1 .241/.375/.533; ConvE MRR .32, Hits@10 .49.
- **Notes**: Specifically designed to remove WN18/FB15k inverse-relation leakage.

### 2.2 WN18RR
- **Task**: Link prediction.
- **KG backend**: WordNet, filtered for inverse-relation leakage (ConvE paper, Dettmers et al. 2018).
- **Size**: WN18 base 40,943 entities/18 relations/151,442 triples; WN18RR triple counts (~86-93K train) **not independently reconfirmed**.
- **Download**: `villmow/datasets_knowledge_embedding` (text-enriched), `TimDettmers/ConvE`.
- **SOTA**: ConvE MRR 0.43, Hits@10 0.51; RotatE MRR .477, Hits@10 .571.
- **Notes**: Entities are WordNet synset IDs — need text mapping for LLM use.

### 2.3 CoDEx (S/M/L)
- **Task**: Link prediction **and** triple classification (both natively supported).
- **KG backend**: Wikidata + Wikipedia (EMNLP 2020, arXiv:2009.07810).
- **Size** (verified from `github.com/tsafavi/codex`):

| | Entities | Relations | Train | Total |
|---|---|---|---|---|
| CoDEx-S | 2,034 | 42 | 32,888 | 36,543 |
| CoDEx-M | 17,050 | 51 | 185,584 | 206,205 |
| CoDEx-L | 77,951 | 69 | 551,193 | 612,437 |

  - Ships **hard negative triples** for valid/test (plausible-but-false) — deliberate design upgrade over FB15k-237.
- **Download**: Official repo includes multilingual (6-language) entity labels+descriptions+Wikipedia extracts — **ready-made text representations for LLM prompting, out of the box**, no entity-resolution step needed (best-prepared KGC benchmark for this study).
- **SOTA (triple classification, CoDEx-S, KoPA Table 3)**: TransE 72.07/72.17 (Acc/F1), RotatE 75.68/75.69, KG-BERT 77.30/80.28, KG-LLaMA 79.43/79.69, **KoPA (SOTA) 82.74/84.11**.

### 2.4 YAGO3-10
- **Task**: Link prediction.
- **Size**: 123,182 entities, 37 relations (ConvE paper, arXiv:1707.01476); train/val/test counts (~1.08M/5K/5K) widely cited but **not independently reconfirmed**.
- **SOTA**: ConvE MRR 0.52, Hits@10 0.66.
- **Notes**: Entity IDs often Wikipedia-article-derived strings (e.g. `Barack_Obama`) — relatively LLM-readable out of the box (not independently re-verified by file inspection).

### 2.5 UMLS (KGC benchmark)
- **Task**: Link prediction + triple classification.
- **KG backend**: UMLS **Semantic Network** (semantic types like `disease_or_syndrome`, not patient data).
- **Size**: 135 entities, 46 relations; train/valid/test 5,216/652+652/661+661 (verified, counted directly from files + KoPA Table 2).
- **Download**: `github.com/yao8839836/kg-bert` — entities **are already human-readable names** ("virus," "disease_or_syndrome") — ideal small benchmark, zero ID-mapping needed.
- **SOTA (triple classification)**: RotatE 92.05/92.23; KG-BERT 77.30/80.28; **KoPA (SOTA) 92.58/92.70**.
- **Notes**: Very small/dense — near-ceiling for strong embedding methods, limited headroom for LLM methods to show improvement.

### 2.6 Wikidata5M
- **Task**: Link prediction (transductive + inductive).
- **Size** (official project page): Transductive 4,594,485 entities/822 relations/~20.6M train triples; inductive split with 7,374 unseen test entities.
- **Download**: `deepgraphlearning.github.io/project/wikidata5m` (HF hosting unconfirmed — rate-limited during research). Ships Wikipedia-derived **text descriptions per entity**, designed for text+structure fusion studies (used by KEPLER).
- **Notes**: Impractical to feed whole-KG-as-context given scale (4.6M entities); typically used with retrieval/sampling.

### 2.7 LLM-based KGC setups

**KoPA** ("Making LLMs Perform Better in KG Completion," arXiv:2310.06671, ACM MM 2024, `github.com/zjukg/KoPA` — note org is `zjukg` not `zjunlp`):
- **Task**: Triple classification on UMLS, CoDEx-S, **FB15K-237N** (a noise-reduced variant, not plain FB15k-237; 13,104 entities/93 relations per paper Table 2, though raw id-files carry legacy 14,541/237 headers — **reconcile before reuse**).
- **Full comparison table (verified, Table 3)** spans TransE/DistMult/ComplEx/RotatE → KG-BERT/PKGC → zero-shot/ICL LLMs → KG-LLaMA/KG-Alpaca → **KoPA (SOTA)** — this is the single most reusable apples-to-apples cross-method table found in this research for a representation-comparison study.
- **Method**: Alpaca-7B backbone; RotatE (dim 512) structural embeddings projected into LLM token space via linear adapter; LoRA rank 64.
- **Caveat**: Public GitHub repo may be a "demo" subset; full data via separate Google Drive link.

**KG-BERT** (arXiv:1909.03193, `github.com/yao8839836/kg-bert`):
- Textualizes entities as names/descriptions and relations as phrases, packs as BERT [SEP]-separated sequences.
- Follow-ups: MTL-KGC, StAR, PKGC (79.60/79.50 on FB15K-237N), KGT5, KG-LLaMA.
- **Important methodological pitfall** (confirmed): KG-BERT/KoPA-style papers report **classification Acc/F1** on a reformulated binary task, while TransE/RotatE/ConvE-family papers report **ranking MRR/Hits@k** — these are **not directly comparable** without consistent reformulation (KoPA handles this by re-running embedding baselines under the classification protocol itself).

---

## 3. Fact Verification / Claim Verification over KG

### 3.1 FactKG
- **Paper**: ACL 2023 (aclanthology.org/2023.acl-long.895, arXiv:2305.06590). `github.com/jiho283/FactKG`.
- **Task**: Binary claim verification (SUPPORTED/REFUTED).
- **KG backend**: DBpedia 2015 dump (frozen; via WebNLG's source version — explicit paper limitation: "does not reflect the latest knowledge").
- **Size**: 108,674 claims (34,462 written + 64,788 model-colloquial + 9,424 presupposition-colloquial); 8:1:1 split with **disjoint triple sets across splits** (deliberate anti-leakage design). Reasoning-type breakdown: One-hop 19,530; Conjunction 37,097; Existence 9,172; Multi-hop 27,262; Negation 15,613.
- **Evidence provision**: **Partial** — train/dev include gold relation-path annotations (e.g. `{'A': [['child','birthYear'],['spouse']]}`), but these are relation sequences, not fully-instantiated triples — a graph walk over DBpedia is still needed to get concrete evidence. **Test evidence is withheld entirely.**
- **Metric**: Accuracy (balanced binary task).
- **SOTA (Table 3)**: Claim-only BERT 65.20 total; Flan-T5 zero-shot 62.70; **With-evidence GEAR (modified) 77.65** total. Majority baseline 51.35%.
- **License/download**: Google Drive link in README; HF hosting unconfirmed (rate-limited).
- **Conclusion from literature survey**: FactKG's own Related Work (fully read) states it is "the first KG-based fact verification dataset... requiring complex reasoning," explicitly distinguishing itself from FB15k/WN18 (single-triple claims = trivial one-hop) and from text/table-grounded FEVER-family benchmarks (FEVER, FEVEROUS, MultiFC, HoVer, VitaminC, FaVIQ, TabFact — none KG-grounded). **No other KG-native FEVER-style benchmark was found** in this research pass (recommend a follow-up search for post-2023 FactKG-citing papers).

---

## 4. KG-to-Text / Text-to-KG

| Benchmark | Direction | Backend | Size | Format | Metrics | HF id | License |
|---|---|---|---|---|---|---|---|
| **WebNLG (+2020)** | G→T (+T→G reverse task) | DBpedia (~450 properties), En+Ru | ~17K triple sets/45K texts (en) | JSON/XML triple sets, connected subgraphs | BLEU-4, METEOR, chrF++, TER, BERTScore, BLEURT | `webnlg-challenge/web_nlg`, `GEM/web_nlg`, `ThiagoCF05/enriched_web_nlg` | CC-BY-NC-SA-4.0 |
| **DART** | G→T | Tables (WikiTableQ/WikiSQL) + WebNLG + E2E | 82,191 | Flat JSON/XML triples, source-tagged | BLEU/METEOR/TER/MoverScore/BERTScore/BLEURT | `Yale-LILY/dart`, `GEM/dart` | MIT |
| **EventNarrative** | G→T | Open KGs, event-centric | ~230,000 pairs | Linked entity/event graph + text | Standard G2T metrics | `kasnerz/eventnarrative` | unconfirmed |
| **Text2KGBench** | T→G (ontology-constrained extraction) | Wikidata (TekGen, 10 ontologies, 13,474 sents) + DBpedia (WebNLG-derived, 19 ontologies, 4,860 sents) | ~18K sentences | OWL/TTL ontology + JSON triple gold | 7 custom metrics (F1, ontology conformance, hallucination rate) | none found | CC-BY-4.0 (code Apache-2.0) |

- **WebNLG**: most widely used G2T benchmark; triples genuinely graph-connected (shared entities), good for triple-list vs. prose vs. JSON comparisons.
- **DART**: larger, more domain-diverse, retains table provenance — good complement for table/JSON-style representation studies.
- **EventNarrative**: fewer LLM-era baselines; mostly evaluated with BART/T5-class models historically.
- **Text2KGBench**: most directly relevant to representation-format studies because it already packages the *same* KG in two forms (ontology + JSON gold) and explicitly scores "faithfulness to ontology" — baselines (Vicuna-13B, Alpaca-LoRA-13B) are far from saturating it (no frontier-model numbers in the original paper).

---

## 5. Graph Reasoning Benchmarks for LLMs (structural, not always semantic KGs — but directly relevant methodologically)

### 5.1 GraphQA / "Talk like a Graph" ★ most relevant prior art
- **Paper**: Fatemi, Halcrow, Perozzi, arXiv:2310.04560, ICLR 2024. Code: `github.com/google-research/google-research/tree/master/graphqa`. HF: `baharef/GraphQA` (CC-BY-4.0).
- **Tasks**: Pure structural graph-reasoning (node degree, node/edge count, edge existence, connected nodes, cycle detection) over randomly generated graphs — not entity-typed KGs.
- **★ Encoding taxonomy** (directly transferable to a KG-representation study):
  - **Node encoding** (6 variants): integers, popular first names, South-Park names, Game-of-Thrones names, politician names, alphabet letters.
  - **Edge encoding** (6 variants): parenthesis/tuple "(X,Y)", "friendship" phrasing, "co-authorship" phrasing, "social network" phrasing, arrow "X→Y", incident/adjacency-list phrasing.
  - Combined into **9 named encoders**: Adjacency, Incident, Friendship, Co-authorship, SP, GOT, Social Network, Politician, Expert(-prompted).
  - **Key finding**: performance varies systematically along three axes — encoding function, task type, and the underlying graph's structural properties (density/degree distribution). Choosing the right encoding changes accuracy by **up to ~60 percentage points**. No universally best encoding. "Build-a-Graph" prompting proposed as an encoding-agnostic booster.
- **Practical take**: Use this as a methodological template — map its node/edge-encoding axes directly onto "triples vs. text vs. JSON/table vs. embeddings" for semantic KGs.

### 5.2 NLGraph
- **Paper**: arXiv:2305.10037, NeurIPS 2023. Code: `github.com/Arthur-Heng/NLGraph`. HF: `tasksource/nlgraph`.
- **Tasks**: 8 tasks (connectivity, cycle, shortest path, topological sort, max flow, bipartite matching, Hamiltonian path, GNN-message-passing simulation), 29,370 problems, easy/medium/hard by graph size.
- **Format**: Raw numeric edge lists → NL descriptions (less systematic encoding-ablation than GraphQA; more prompting-strategy focused: zero-shot/few-shot/CoT/Build-a-Graph/Algorithmic Prompting).
- **Findings**: LLMs show only preliminary graph reasoning ability; prompting gains shrink as complexity grows; Build-a-Graph/Algorithmic Prompting improve 3–17 pts but hardest tasks remain largely unsolved.

### 5.3 GraphInstruct — **name collision, disambiguate by arXiv ID**
- **(a) Luo et al.**, arXiv:2403.04483 — 21 tasks, dynamic/parameterizable graph generation, CoT traces; code `github.com/CGCL-codes/GraphInstruct`; no HF dataset found.
- **(b) Chen et al. / GraphWiz**, arXiv:2402.16029 (KDD 2024) — 72.5K instruction samples, 9 tasks (cycle detection, connectivity, bipartite check, topological sort, shortest path, triangle counting, max flow, Hamiltonian path, subgraph matching); code `github.com/Graph-Reasoner/Graph-Reasoning-LLM`; HF `GraphWiz/GraphInstruct(-RFT-72K/-DPO/-Test)` (Apache-2.0).
  - **SOTA**: GPT-4 zero-shot 27.67% → GPT-4 2-shot 43.81% → naive SFT Mistral-7B 46.56% → GraphWiz(Mistral-7B) 53.75% → GraphWiz-DPO(Mistral-7B) 58.22% → **LLaMA2-7B GraphWiz-DPO 65.00%** (best). Targeted instruction-tuning roughly doubles GPT-4's closed gap.

### 5.4 GraphArena
- **Paper**: arXiv:2407.00379, ICLR 2025. Code: `github.com/squareRoot3/GraphArena` (data via Google Drive, not GitHub-hosted; no HF dataset).
- **Tasks**: 4 polynomial (e.g. Shortest Distance) + 6 NP-complete (e.g. TSP, Min Vertex Cover) real-world graph computation problems (OGB/molecule graphs).
- **Evaluation**: 4-way rubric — correct / suboptimal / hallucinatory / missing (useful for studying whether representation choice increases hallucination specifically, not just accuracy).
- **SOTA**: DeepSeek-R1 best (0.795 avg); Claude-3.5-Sonnet 0.495; GPT-4o 0.435; drops sharply from P-small (0.976) to NP-large (0.431) even for the best model.

### 5.5 GPT4Graph
- **Paper**: arXiv:2305.15066. **No public code/dataset repo located** (multiple guessed URLs 404'd; survey repos cite the paper without a code link). Treat SOTA numbers as unverified pending PDF extraction.
- **Tasks**: 10 tasks spanning both structural and semantic graph comprehension (bridges toward real KGs, unlike GraphQA/NLGraph).

### 5.6 LLM4DyG (dynamic/temporal graphs)
- **Paper**: arXiv:2310.17110, KDD 2024. Code: `github.com/wondergo2017/LLM4DyG`.
- **Tasks**: 9 spatial-temporal tasks over time-stamped dynamic graphs — the only benchmark surveyed here built specifically for temporal KGs.
- **Method**: Disentangled Spatial-Temporal Thoughts (DST²) prompting. No HF dataset; data generated on-the-fly.
- **Findings**: difficulty scales sharply with graph size/density, relatively insensitive to time span.

### 5.7 GraphText (bonus, found independently)
- Converts graphs into a graph-syntax-tree-derived text sequence enabling training-free in-context graph reasoning competitive with supervised GNNs — another representation method worth comparing against plain triple-dumps.

---

## 6. Multi-hop QA with KG Context

**Important caveat (verified)**: HotpotQA, 2WikiMultihopQA, and MuSiQue are **Wikipedia-passage** QA datasets, not natively KG-grounded. "KG context" is bolted on via LLM/OpenIE-extracted graphs (e.g., **HippoRAG**, arXiv:2405.14831, `github.com/OSU-NLP-Group/HippoRAG`, which builds passage-derived graphs + Personalized PageRank retrieval and benchmarks on exactly these three). **GNN-RAG uses WebQSP/CWQ, not HotpotQA** — don't conflate.

| Benchmark | KG-nativeness | Size | Metrics | HF id | License |
|---|---|---|---|---|---|
| HotpotQA | Not native; used via HippoRAG-style constructed graphs | ~113K (90,564/7,405 train/dev) | EM/F1 (answer + supporting-fact + joint) | `hotpotqa/hotpot_qa` | CC BY-SA 4.0 |
| 2WikiMultihopQA | **Most KG-native** of the three — built using Wikidata, ships `evidences_id`/`answer_id` aligned to Wikidata, plus a hyperlink paragraph graph | ~192K | Answer/Sup/**Evidence** (triple-level)/Joint EM-F1 | mirrors exist but unconfirmed reliability | unclear (Wikipedia/Wikidata-derived) |
| MuSiQue | Not native (composed from SQuAD/NQ/T-REx/MLQA/Zero-Shot RE; faint KG lineage via T-REx) | train/dev/test (test hidden) | Answer F1, Support F1 | — | CC BY 4.0 |

---

## 7. Commonsense / Medical KG-Grounded QA

All three directly confirmed via QA-GNN (`github.com/michiyasunaga/qagnn`) and GreaseLM (`github.com/snap-stanford/greaselm`) repos — the de facto standard data-release source cited by essentially all subsequent KG-augmented-LM papers.

### 7.1 CommonsenseQA + ConceptNet
- **KG backend**: ConceptNet, preprocessed by QA-GNN (42 relation types merged into 17).
- **Pre-extracted subgraphs**: **Yes** — `download_preprocessed_data.sh` (QA-GNN) / Google Drive (GreaseLM) ship `statement/grounded/graphs` folders ready to use.
- **Metric**: Accuracy (IH-dev/IH-test). GreaseLM: IH-dev 79.0%, IH-test 74.0%.
- **HF**: `tau/commonsense_qa` (CC BY 4.0); ConceptNet is CC BY-SA 4.0.

### 7.2 OpenBookQA + ConceptNet
- **Size**: train 4,957 / val 500 / test 500 (`allenai/openbookqa`).
- **Pre-extracted subgraphs**: **Yes**, same QA-GNN/GreaseLM pipeline bundle.
- **SOTA**: GreaseLM pretrained checkpoint test acc **84.8%**; note "training is unstable... likely because the dataset is small."

### 7.3 MedQA + biomedical KG
- **KG backend**: **Not UMLS directly** in QA-GNN/GreaseLM — uses a graph built from **Disease Database (DDB) + DrugBank**.
- **Pre-extracted subgraphs**: **Yes** — `data_preprocessed_biomed.zip` (`medqa_usmle/`, `ddb/` folders).
- **SOTA**: GreaseLM test acc **38.5%** (much harder than CSQA/OBQA).
- **HF**: `GBaker/MedQA-USMLE-4-options`. PubMedQA (`qiaojin/PubMedQA`) exists separately but **no confirmed standard UMLS-subgraph release** comparable to QA-GNN's for it — flagged as a gap.
- **Related**: Graph Neural Prompting (GNP, arXiv:2309.15427, AAAI 2024) evaluates exactly this commonsense+biomedical combo with accuracy, using a GNN-encoder + cross-modality attention "soft prompt" — a good methodological reference for embedding-as-prompt vs. textualized-triple comparisons.

---

## 8. Holistic / Dedicated KG-LLM Representation Benchmark Suites (2024–2025)

All five seed candidates confirmed real and distinct; two additional highly relevant papers found independently (Talk like a Graph, NLGraph — already covered in §5).

### 8.1 KG-LLM-Bench ★ (confirmed, arXiv:2504.07087, NAACL-HLT 2025 KnowledgeNLP Workshop)
- **This is the single most directly on-topic prior work.** Abstract: "comprehensive and extensible benchmark spanning five knowledge graph understanding tasks... extensive experiments with **seven language models and five textualization strategies**."
- Confirmed one strategy is structured JSON (exact prompt text retrieved: *"The knowledge graph is presented as a structured JSON format..."*).
- **Gap**: Full methodology (all 5 tasks, all 5 textualization strategies, quantitative results) could not be extracted — arXiv HTML/ar5iv renders only a fragment across all mirrors tried. **No public code/HF repo located.** Strongly recommend a dedicated PDF-based close read before citing specific findings — this paper should anchor the related-work section.

### 8.2 KGQAGen (confirmed, arXiv:2505.23495, NeurIPS 2025 D&B Track)
- **Not a representation-comparison paper** — a **benchmark-quality diagnostic**. Audited 16 popular KGQA datasets (incl. WebQSP, CWQ) and found only **57% average factual correctness** in their ground-truth annotations.
- Produces **KGQAGen-10k** (10,000 QA instances, Wikidata-grounded, SPARQL-verified, with proof triples + logical constraints). Code: `github.com/liangliang6v6/KGQAGen`; HF: `huggingface.co/datasets/lianglz/KGQAGen-10k`.
- **Critical caveat for this project**: if comparing KG representations across existing KGQA benchmarks, ~43% average label-error rate in the underlying data is a serious confound — cross-benchmark performance gaps may reflect data-quality noise rather than representation effects.

### 8.3 LLM-KG-Bench 3.0 (confirmed, arXiv:2505.13098, ESWC 2025)
- Focused on LLMs **generating/manipulating** KG artifacts (RDF/Turtle, SPARQL), not consuming different textualizations for QA — but does **explicitly compare Turtle vs. JSON-LD serialization** for generation tasks. Code: `github.com/AKSW/LLM-KG-Bench` (MPL 2.0, Zenodo-archived). Evaluated 30+ LLMs across v1.0→v3.0.
- Related: arXiv:2509.19347 applies cognitive-complexity taxonomies to characterize its tasks.

### 8.4 KoLA (confirmed, arXiv:2306.09296, ICLR 2024)
- Four-level knowledge-ability taxonomy (memorization/understanding/applying/creating), 19 tasks, Wikipedia + "emerging corpora" for unseen-knowledge testing. **Not a textualization-comparison paper** — a knowledge-probing benchmark; useful as a "how much does the LLM already know without KG" control condition. Leaderboard at kola.xlore.cn (JS-rendered, numbers not extracted).

### 8.5 Head-to-Tail (confirmed, arXiv:2308.10168, NAACL 2024)
- Knowledge-probing stratified by entity popularity (head/torso/tail) built from DBpedia (Dec 2022) + IMDb/Goodreads/MAG+DBLP. **18K QA pairs**, 16 LLMs evaluated. Code: `github.com/facebookresearch/head-to-tail` (CC BY-NC 4.0).
- **Reproducibility caveat**: repo doesn't ship the original QA data directly (third-party KG licensing); released templates differ from the paper's (ChatGPT-assisted in paper vs. Llama-assisted in repo) — **exact paper numbers not reproducible from the public repo alone**.
- **Relevant complementary axis**: cross entity-popularity (head/torso/tail) with representation format — does format matter more for tail entities where LLMs have less parametric fallback knowledge?

---

## Recommended Short-List (3–6 benchmarks) for a Controlled Representation-Comparison Study on Modest Compute

| Rank | Benchmark | Why |
|---|---|---|
| **1** | **RoG-WebQSP / RoG-CWQ** (`rmanluo/RoG-webqsp`, `rmanluo/RoG-cwq`) | Real Freebase-grounded KGQA with **ready-made, no-infrastructure subgraphs** (`graph` field as triple lists) — you can trivially re-render the same gold subgraph as triples, natural-language text, JSON, or feed it through an embedding model without ever touching a SPARQL endpoint. Widely used by RoG/GNN-RAG, so numbers are comparable to a large existing literature. Both single-hop (WebQSP) and multi-hop/compositional (CWQ) variants let you study hop-depth × representation interaction. |
| **2** | **MetaQA (1/2/3-hop)** | Smallest possible KG (flat `kb.txt`), domain-closed, fully bundled — ideal for a cheap, fast pilot/sanity-check across representation conditions before scaling to Freebase-size graphs. Hop-depth variants (1/2/3) give a built-in difficulty ladder. |
| **3** | **CoDEx-S/M** (+ KoPA's reuse of it) | Best-prepared KGC benchmark for text representations (entities already carry human-readable multilingual labels/descriptions — no MID/ID resolution needed), has a published apples-to-apples table spanning embedding methods → KG-BERT → zero-shot/ICL LLMs → fine-tuned LLM-adapters (KoPA), directly reusable as a reference/validation point for your own representation ablation. Small enough (CoDEx-S: 2,034 entities) for modest compute. |
| **4** | **"Talk like a Graph" / GraphQA** | Not a semantic KG, but the **closest existing methodological template** for exactly this research question — a published, systematic node-encoding × edge-encoding ablation with a quantified "up to 60 pts" effect size. Use it to validate your experimental design/metrics before running the more expensive semantic-KG studies, and cite its taxonomy as the basis for your own representation conditions (triples ≈ "Adjacency/Incident" encodings; text ≈ "Friendship/Social Network" phrasing style; structured JSON ≈ a new condition to add). |
| **5** | **CRAG** | Fully self-contained mock KG/API (no external dependency at all), moderate size (4,409 QAs), explicitly tags which questions are "KG questions" via the `popularity` field, and already reports known accuracy ceilings for current LLMs/RAG (34–63%) — gives calibrated headroom to detect representation effects. Good for a held-out "generalization" check beyond Freebase/Wikidata-only benchmarks. |
| **6 (optional, quality-control)** | **KGQAGen-10k** | Not for the main comparison, but valuable as a **clean, SPARQL-verified gold-standard control set** (Wikidata-grounded, with proof triples) to cross-check findings on WebQSP/CWQ against a dataset known to have much lower label-error rate — mitigates the "57% average factual correctness in popular KGQA datasets" pitfall documented by its own paper. |

**Why not GrailQA/QALD/LC-QuAD for a first pass**: all three require a *live* Freebase/DBpedia/Wikidata SPARQL endpoint to get gold answers/evidence — this reintroduces exactly the infrastructure dependency a representation-comparison study wants to avoid, and conflates "representation effect" with "retrieval/entity-linking effect." Use them only as a later generalization check once the controlled, subgraph-provided benchmarks establish a baseline.

---

## Known Evaluation Pitfalls (confirmed across sources)

1. **Answer matching / metric inconsistency**: KGQA papers mix EM, Hits@1, and F1 inconsistently across benchmarks and even across papers reporting on the *same* benchmark (e.g., WebQSP/CWQ results in RoG vs. GNN-RAG). KGC papers split further into **ranking metrics** (MRR/Hits@k, used by TransE/RotatE/ConvE-style embedding papers) vs. **classification metrics** (Accuracy/F1 on a reformulated binary task, used by KG-BERT/KoPA-style LLM papers) — these two families are **not directly comparable** unless a paper explicitly reformulates one task as the other under a shared protocol (as KoPA does by re-running embedding baselines under its own classification setup).
2. **Data leakage / pretraining contamination**: Many of these benchmarks (WebQSP, CWQ, CommonsenseQA, HotpotQA, FB15k-237/WN18RR via Wikipedia/WordNet text) are old and widely mirrored across the web, making LLM pretraining contamination a real risk — any "zero-shot" LLM number on these should be treated cautiously. KoLA's "emerging corpora" design and Head-to-Tail's long-tail-entity framing are explicit attempts to control for this.
3. **Train/test overlap within a benchmark**: MuSiQue explicitly documents and mitigates leakage from its seed single-hop datasets (ships ID lists to exclude). FactKG deliberately enforces **disjoint triple sets across train/dev/test** specifically to prevent a model from memorizing seen triples — a good design pattern to look for when selecting benchmarks.
4. **Label/ground-truth quality**: KGQAGen's audit found only **57% average factual correctness** across 16 widely-used KGQA datasets (including WebQSP, CWQ) — cross-benchmark or cross-paper performance differences attributed to "representation" may actually reflect label noise. Always sanity-check or cross-validate against a verified subset (e.g., KGQAGen-10k) when precision matters.
5. **Freebase deprecation**: The original public Freebase service is shut down; benchmarks requiring a *live* endpoint (GrailQA, parts of SimpleQuestions, some FreebaseQA setups) require self-hosting a Virtuoso triplestore from a static dump — a major practical and reproducibility barrier that pre-extracted-subgraph releases (RoG, FreebaseQA's bundled subset, CRONQUESTIONS' embeddings) specifically avoid.
6. **Entity-ID opacity vs. text-readiness**: FB15k-237/WN18RR ship opaque Freebase MIDs/WordNet synset IDs by default — giving these "as-is" to an LLM is meaningless; a text-mapping step (e.g., `villmow/datasets_knowledge_embedding`) is mandatory and itself constitutes a representation choice that must be controlled for and reported. CoDEx and UMLS avoid this problem natively (human-readable labels shipped), making them fairer "representation-only" testbeds.
7. **License inconsistency across mirrors**: Several benchmarks have been re-uploaded to HuggingFace by third parties with different (and sometimes incompatible) license tags than the canonical source — confirmed discrepancies for LC-QuAD 2.0 (CC-BY-3.0 vs GPL-3.0 mirrors) and KQA Pro (CC BY-SA 4.0 per authors vs MIT tag on one HF mirror). Always verify the specific mirror's license before use/redistribution.
8. **Benchmark name collisions**: "GraphInstruct" refers to two unrelated 2024 resources (Luo et al.'s 21-task dynamic generator, arXiv:2403.04483, vs. Chen et al./GraphWiz's 9-task fixed dataset, arXiv:2402.16029) — always disambiguate by arXiv ID in write-ups.
9. **Paper-vs-repo reproducibility gaps**: Head-to-Tail's public repo cannot exactly reproduce the paper's published numbers (different question-generation templates due to licensing); KoPA's public GitHub data may be a partial "demo" release pending a fuller Google-Drive-hosted dataset. Always check whether a repo's bundled data matches what the paper's headline numbers were computed on.

---

## Residual Gaps Flagged for Follow-up

- Exact RoG/GNN-RAG numeric results tables (Hits@1/F1) were not extracted from ar5iv in this pass — re-verify Table 2 of arXiv:2310.01061 and arXiv:2405.20139 directly before quoting figures.
- GrailQA's exact train/dev/test split sizes, QALD-9/10's exact question counts, and WN18RR/YAGO3-10's exact split triple counts were not independently reconfirmed (only totals/entity-relation counts were).
- CR-LT-KGQA's and BioKGBench's code/data repos need a corrected, direct fetch (initial guessed URLs 404'd; BioKGBench's correct repo `westlake-autolab/BioKGBench` was identified but not yet opened).
- KG-LLM-Bench's full task list, all 5 textualization strategies, and quantitative results require a PDF-based extraction (web renderers only returned fragments) — this is the highest-priority follow-up given its direct relevance.
- No newer (2024–2025) KG-native FEVER-style fact-verification benchmark beyond FactKG was found; a dedicated "papers citing FactKG" search is recommended.
- HuggingFace hosting for CoDEx, Wikidata5M, and FactKG could not be confirmed/denied due to persistent rate-limiting during research — recommend a direct re-check at huggingface.co/datasets.
