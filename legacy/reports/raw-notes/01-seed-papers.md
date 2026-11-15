# Deep-Dive Summaries of Three Seed Papers

---

## Paper 1: LLM-empowered knowledge graph construction: A survey

- **Full title:** *LLM-empowered knowledge graph construction: A survey*
- **Authors:** Haonan Bian (Xidian University, Xi'an, China) — single-author survey
- **Year/venue:** Posted 23 Oct 2025, arXiv preprint (cs.AI), not yet published at a venue
- **arXiv ID / URL:** 2510.20345 — https://arxiv.org/abs/2510.20345 (HTML: https://arxiv.org/html/2510.20345v1)
- **Core question:** How are LLMs reshaping the classical three-layer KG construction pipeline — ontology engineering, knowledge extraction, and knowledge fusion — and what are the emerging schema-based vs. schema-free paradigms?

### Relevance / nature of the paper
This is **not an empirical benchmark paper** but a structural survey of *KG construction* methods (building KGs with LLM help), rather than a direct empirical study of how different KG *presentation formats* affect LLM QA/reasoning performance. It is tangential but useful background/context (and a citation source) for the review topic, particularly its final "Future Applications" section (6.1, 6.4), which explicitly discusses KGs as structured input/memory for LLM reasoning.

### KG representation formats studied/discussed (conceptual, not benchmarked)
No direct experiment comparing formats; instead it discusses format-related concepts qualitatively:
- **Instance-level triples / raw extracted graphs** generated via open information extraction (e.g., GraphRAG, OntoRAG) — "data-to-schema" bottom-up induction.
- **Ontology/schema representations in OWL** (top-down; Ontogenia, CQbyCQ, NeOn-GPT, LLMs4Life) — formal logical axioms, classes, object/data properties.
- **Open KG triples (schema-free)** via OIE (EDC framework: Extract→Define→Canonicalize), AutoRE's "Relation–Head–Facts" (RHF) structured output.
- **Dynamic/temporal knowledge graphs (TKG)** as agent memory (Zep), and "memory notes" with metadata (A-MEM).
- **Multimodal KGs (MMKG)** combining text, images, embeddings (VaLiK, KG-MRI).
No example format strings/snippets of a specific triple notation are given (survey remains abstract/descriptive, no literal format examples like "(h, r, t)" syntax reproduced for benchmarking).

### Models used
None run experimentally — this is a secondary/survey synthesis of other papers' models (e.g., GPT-4 used inside the cited CQ-based ontology frameworks). No open/closed model comparison performed by the author.

### Benchmarks/datasets
None used directly; the survey references others' use of ontology-construction pipelines and frameworks (AutoSchemaKG, LKD-KGC, KARMA, ODKE+, Graphusion) but does not report dataset sizes or run comparative experiments itself.

### Metrics
None (survey, not an experimental study).

### Key quantitative findings
**None** — no numeric results comparing representation formats; the paper is qualitative/taxonomic.

### Stated limitations
The paper doesn't explicitly list its own study limitations (typical survey format) but does note field-level limitations it surveys: traditional pipelines suffer scalability/data-sparsity, expert dependency, and pipeline fragmentation (cumulative error propagation); LLM-based methods still face "challenges... in scalability, reliability, and continual adaptation" (Conclusion, §7).

### Relevance to our topic
Useful as a **conceptual framing / citation hub** for the survey project: it frames the shift from "LLMs for Ontology Engineering" to "KGs for LLMs," and section 6.1 ("KG-based Reasoning for LLMs") and 6.4 ("New Roles for KGs... Beyond RAG") directly discuss KGs as structured input/memory substrates for LLM reasoning — i.e., the representation-for-LLM-consumption angle our project studies, but at a high level without benchmarking. It also surfaces several very recent (2024–2025) frameworks worth following up on for format-related work (EDC, AutoSchemaKG, KGGEN, A-MEM/Zep as dynamic KG "memory" formats).

### Notable papers cited (relevant to KG representation for LLMs / KG-LLM benchmarks)
1. Pan et al., 2024 — "Unifying Large Language Models and Knowledge Graphs: A Roadmap" (cited as Pan et al., 2024; well-known arXiv 2306.08302) — foundational KG-LLM roadmap.
2. Edge et al., 2024 — GraphRAG: "From Local to Global: A Graph RAG Approach to Query-Focused Summarization" — arXiv:2404.16130
3. Zhang & Soh, 2024 — EDC (Extract–Define–Canonicalize) framework — schema induction from open triples.
4. Bai et al., 2025 — AutoSchemaKG — arXiv:2505.23628 — dynamic schema induction from web-scale corpora.
5. Ye et al., 2023 — AdaKGC — dynamic schema evolution for extraction.
6. Mo et al., 2025 — KGGEN — two-stage entity/relation LLM extraction.
7. Xue et al., 2024 — AutoRE — Relation–Head–Facts (RHF) extraction pipeline.
8. Xu et al., 2025 — A-MEM — note-based dynamic memory KG for agents.
9. Rasmussen et al., 2025 — Zep — temporal knowledge graph for agent memory.
10. Liu et al., 2025 — VaLiK — vision-to-language multimodal KG construction.

---

## Paper 2: Large Language Models Can Better Understand Knowledge Graphs Than We Thought

- **Full title:** *Large Language Models Can Better Understand Knowledge Graphs Than We Thought*
- **Authors:** Xinbang Dai (Southeast University), Yuncheng Hua (UNSW, corresponding author), Tongtong Wu (Monash University), Yang Sheng (Nanjing Univ. of Posts and Telecommunications), Qiu Ji (NJUPT), Guilin Qi (Southeast University)
- **Year/venue:** Submitted Feb 2024, latest v4 23 Jan 2025; targeted at journal **Knowledge-Based Systems**
- **arXiv ID / URL:** 2402.11541 — https://arxiv.org/abs/2402.11541 (HTML: https://arxiv.org/html/2402.11541)
- **Core question:** Which KG input format (ranging from unordered linearized triples to fluent natural-language text) is most effective for prompting LLMs to answer fact-intensive questions, and why (via literal-level and attention-level analysis)?

### KG representation formats studied (exhaustive, with examples)
Five levels of "KG injection" format tested in the **Triple-to-Text** experiment:
1. **Omitting Subgraph (g₀)** — no KG given, baseline.
2. **Unordered Triples (g_u)** — randomly shuffled linearized triples, e.g. `(DZ Bank building, architect, Frank Gehry)`.
3. **Meta Path (g_m)** — triples chained via shared head/tail entities into a path.
4. **Natural Language, rule-based (g_r)** — heuristic template conversion of triples to NL sentences.
5. **Natural Language, model-based (g_f)** — fluent NL generated by a data-to-text model (MVP).

Separately, in the **Text-to-Triple** experiment they compare:
- **Human-written Document text** vs. **randomly shuffled linearized Triples** (ground-truth annotated, no generation-quality confound).

They also test **triple organization/ordering strategies** (given that unordered triples win):
- **Grouping** — triples bucketed into high/medium/low relevance to the question (via a BERT cross-encoder relevance score), e.g., "Here are some triples that are highly relevant... (DZ Bank building, architect, Frank Gehry)... Here are some that are less relevant..."
- **Ranking** — triples sorted descending by relevance score.
- **Scoring** — each triple appended with a numeric relevance score, e.g., `(DZ Bank building, architect, Frank Gehry) | 0.9981`.

Also test **noisy/incomplete KG** robustness: node replacement (random wrong facts) and node deletion (incompleteness), at ratios 10–90%, applied to the linearized-triple format.

### Models used (open/free status noted)
- **ChatGPT** (closed/API) and **GPT-4** (closed/API) — used in Text-to-Triple experiment and some comparisons.
- **Vicuna 7B** and **Vicuna 13B** (open weights, LLaMA-based) — used throughout literal-level, attention-level, prompt-strategy and robustness experiments.
- **Llama3 13B** (open) — used in the Text-to-Triple table.
→ Mix of closed (ChatGPT/GPT-4) and open (Vicuna 7B/13B, Llama3 13B) models; Vicuna is the main open model used for attention-level mechanistic analysis.

### Benchmarks/datasets (with sizes, task type)
- **QALD-7** (KGQA over Wikidata via SPARQL) — 215 train / 50 test questions; after filtering, 64 retained questions used.
- **LC-QuAD 2.0** (KGQA, Wikidata+DBpedia) — 24k train / 6046 test; 2000 randomly sampled for experiments.
- **KQAPro** (KGQA with explicit compositional programs) — 94k train / 10k test; 2000 sampled.
- **DocRED** (document-level relation extraction, Wikipedia-derived) — 5,053 annotated documents; 800 documents with ≥3-hop paths sampled, generating 1/2/3-hop QA questions.
- **ChemDisGene** (biomedical relation extraction, Comparative Toxicogenomics Database abstracts) — 523 abstracts; 518 1-hop, 491 2-hop, 243 3-hop questions generated — used as a **domain-specific** KG test.
All datasets repurposed into **QA tasks** (entity enumeration, counting, ranking, comparison, truthfulness) via multi-hop question templates (inspired by MetaQA), since QA offers objective, EM-based scoring.

### Metrics
- **Exact Match (EM)** based on SQuAD-style evaluation, with a Wikidata alias table to normalize entity mentions.
- **Average attention proportion** (custom metric, Eq. 1–2): proportion of attention from the final prediction token to tokens belonging to the gold answer, aggregated per dataset.
- **Question-relevance scorer accuracy**: cross-encoder achieved 98.89% accuracy classifying triple-question relevance.
- **Performance drop (↓)**: max-minus-min performance across corruption ratios (robustness table).

### Key quantitative findings (numbers comparing representations)
- **Format ranking** (Triple-to-Text, across QALD-7/LC-QuAD2.0/KQAPro): performance consistently decreases along g_u > g_m > g_r > g_f > g_o — unordered triples beat all NL variants.
- **Text-to-Triple (Table 1)**, e.g. DocRED 1-hop EM: ChatGPT Text 55.25 vs. Triple 73.38; GPT-4 Text 59.16 vs. Triple 75.48; Vicuna-13B Text 47.62 vs. Triple 73.26 — triples outperform human-written text by roughly 15–26 points at 1-hop, with the gap narrowing but persisting at 2–3 hops (e.g., GPT-4 2-hop: 19.37 vs 22.96; 3-hop: 17.68 vs 25.27).
- On the domain-specific **ChemDisGene**, absolute scores drop sharply vs. DocRED (e.g., ChatGPT 1-hop 43.47/57.54 vs. DocRED's 55.25/73.38), showing LLMs handle general-domain (Wikidata) KGs better than specialized biomedical KGs.
- **Attention analysis (Table 2):** Vicuna 7B/13B consistently show higher attention proportion toward answer tokens under g_u than g_f, in both Single and Double presentation modes (e.g., Vicuna-13B KQAPro Single: g_f 2.78 vs g_u 4.69).
- **Prompt-strategy results (Table 4):** No universal winner — ChatGPT prefers "Scoring" (e.g., KQAPro: g_u 54.03 → Scoring 54.03, tie; LC-QuAD2.0: g_u 50.60 → Scoring 52.48, gain), while Vicuna models prefer "Ranking" (e.g., Vicuna-13B LC-QuAD2.0: g_u 42.98 → Ranking 45.13).
- **Robustness (Table 5):** at 90% corruption, ChatGPT degrades more than Vicuna in several cases (overall performance-drop ↓ values of 20.14–34.26 across datasets/models), and the paper concludes larger models (ChatGPT) are *less* robust to noisy/incomplete subgraphs than smaller Vicuna models — an inverse relationship between model scale and robustness to corrupted KG input.

### Stated limitations
- Model-generated NL text (g_f) quality could confound Triple-to-Text results — addressed via the separate Text-to-Triple experiment with human-annotated ground truth, but the authors acknowledge this as a validity concern requiring the complementary design.
- Different LLMs show inconsistent preferences for triple-ordering strategies, meaning "no universal prompt" exists — the authors explicitly caution that researchers must run model-specific experiments rather than assume one best strategy.
- Domain-specific (biomedical) KG understanding remains weak across all models, a limitation the authors flag as an open problem.
- Scale findings (larger model → less robust) are based on relatively few model families (ChatGPT vs Vicuna, two sizes) — generalization across many more and newer LLMs is not established within the paper itself.

### Relevance to our topic
**Directly central** — this is exactly an empirical representation-format comparison study. Its findings imply that **benchmark comparisons of KG-LLM methods are highly sensitive to prompt format choice**: a method presenting KG facts as NL text could appear weaker not because of worse retrieval/reasoning but purely due to format mismatch with how LLMs attend to information; conversely, apparent gains from triple-organization tricks (grouping/ranking/scoring) are model-specific, so cross-paper comparisons that fix one prompt format risk systematically favoring or penalizing particular LLMs. Also directly relevant: larger/more capable models are shown *less* robust to noisy KGs, meaning benchmark rankings could flip depending on injected-noise conditions — an important caveat for evaluation methodology.

### Notable papers cited (relevant to KG representation for LLMs / benchmarks)
1. Baek et al., 2023 — "Knowledge-Augmented Language Model Prompting for Zero-Shot KGQA" (linearized triples directly into LLM prompts).
2. Sen, Mavadia & Saffari, 2023 — "Knowledge Graph-Augmented Language Models for Complex QA."
3. Wu et al., 2023 — "Retrieve-Rewrite-Answer: A KG-to-Text Enhanced LLMs Framework for KGQA" — arXiv:2309.11206.
4. Guo et al., 2024 — "KnowledgeNavigator: Leveraging LLMs for Enhanced Reasoning over KG."
5. Jiang et al., 2023 — "StructGPT: A General Framework for LLM to Reason over Structured Data."
6. Li et al., 2023 — "Graph Reasoning for Question Answering with Triplet Retrieval."
7. Wen, Wang & Sun, 2024 — "MindMap: Knowledge Graph Prompting Sparks Graph of Thoughts in LLMs."
8. Sclar et al., 2023 — "Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design" (arXiv:2310.11324) — motivates format-sensitivity premise.
9. Wang et al. (Label words are anchors), 2023 — attention/in-context-learning mechanism paper underlying the attention-analysis methodology.
10. Tan et al., 2023 — "Can ChatGPT Replace Traditional KBQA Models? An In-depth Analysis of QA Performance of the GPT LLM Family."

---

## Paper 3: Exploring Large Language Models for Knowledge Graph Completion

- **Full title:** *Exploring Large Language Models for Knowledge Graph Completion*
- **Authors:** Liang Yao (Sun Yat-sen University), Jiazhen Peng (Tencent Inc.), Chengsheng Mao (Northwestern University), Yuan Luo (Northwestern University)
- **Year/venue:** Submitted Aug 2023, latest v5 13 Feb 2025; arXiv preprint (cs.CL), code released at github.com/yao8839836/kg-llm
- **arXiv ID / URL:** 2308.13916 — https://arxiv.org/abs/2308.13916 (HTML: https://arxiv.org/html/2308.13916v5)
- **Core question:** Can LLMs (via instruction tuning) outperform classical KG embedding/PLM methods on standard KG completion tasks — triple classification, relation prediction, entity/link prediction — by treating KG triples purely as text sequences?

### KG representation formats studied (exhaustive, with examples)
The paper's "representation format" is fundamentally **triples converted into natural-language-style prompt/response pairs** (textual sequence modeling), rather than a direct multi-format comparison like Paper 2. Concretely:
1. **Triple classification prompt:** "Is this true: Steve Jobs founded Apple Inc.?" → expected response "Yes, this is true."
2. **Relation prediction prompt (multiple-choice over relation vocabulary):** "What is the relationship between Steve Jobs and Apple Inc.? Please choose your answer from: was born in || founded || is citizen of || … || plays for." → "Steve Jobs founded Apple Inc."
3. **Entity (link) prediction prompt (tail):** "Steve Jobs founded" → "Apple Inc."; (head): "What/Who/When/Where/Why founded Apple Inc.?" → "Steve Jobs founded Apple Inc."
4. **Structural augmentation — neighbor-entity injection:** entity prediction prompts enriched with K=5 sampled neighboring entities, e.g., "Giving the neighbors of Steve Jobs: Steve Wozniak || USA || Bill Gates || male || California. Complete the fact: Steve Jobs founded" (tested as "KG-LLaMA2-13B + 5 Neighbors").
Entity/relation **text descriptions** (not just IDs) are used as the surface form fed to the LLM, following the KG-BERT convention.

### Models used (open/free status noted)
- **LLaMA (v1, 7B/13B) and LLaMA2-13B** — **open weights**; fine-tuned via **LoRA** (low-rank adaptation) → named **KG-LLaMA**.
- **ChatGLM-6B** — **open weights**; fine-tuned via **P-tuning v2** → named **KG-ChatGLM-6B**.
- **ChatGPT** and **GPT-4** — **closed/API-only**, used zero-shot via web interface for comparison, not fine-tuned.
→ Core contribution models (KG-LLaMA, KG-ChatGLM) are fully open and fine-tunable; closed models (ChatGPT/GPT-4) serve only as zero-shot baselines, and the paper's headline finding is that the **smaller open fine-tuned models beat the larger closed zero-shot models**.

### Benchmarks/datasets (with sizes, task type)
| Dataset | #Entities | #Relations | #Train | #Dev | #Test | Task |
|---|---|---|---|---|---|---|
| WN11 | 38,696 | 11 | 112,581 | 2,609 | 10,544 | Triple classification |
| FB13 | 75,043 | 13 | 316,232 | 5,908 | 23,733 | Triple classification |
| WN18RR | 40,943 | 11 | 86,835 | 3,034 | 3,134 | Entity/link prediction |
| YAGO3-10 | 123,182 | 37 | 1,079,040 | 5,000 | 5,000 | Entity/link prediction, relation prediction |
Due to GPT-4 API access limits, 100-example subsets were sampled: **FB13-100** and **YAGO3-10-100**.

### Metrics
- **Triple classification accuracy** (%) — WN11/FB13 and FB13-100 manual-labeled subsets.
- **Hits@1** for entity (link) prediction (WN18RR, YAGO3-10, YAGO3-10-100), averaged over head and tail prediction directions.
- **Hits@1** for relation prediction (YAGO3-10, YAGO3-10-100).

### Key quantitative findings (numbers comparing representations/models)
- **Triple classification (Table II):** KG-LLaMA2-13B achieves 96.6% (WN11) / 90.7% (FB13), avg 93.7% — best overall, beating KG-BERT(a) (91.9% avg) and classic embeddings (TransE 78.7%, DistMult-HRS 89.0%). Raw (non-fine-tuned) LLaMA-7B/13B score only 15.1%/22.9% avg — showing that without instruction tuning, LLMs perform very poorly on this text-sequence task.
- **FB13-100 (Table III), human-evaluated:** GPT-4 0.94, KG-LLaMA-13B 0.94 (tie), ChatGPT 0.90, KG-LLaMA-7B 0.93 — i.e., **a fine-tuned 13B open model matches GPT-4**, despite being far smaller and open.
- **Entity/link prediction Hits@1 (Table IV):** KG-LLaMA2-13B + 5 Neighbors reaches 0.3151 (WN18RR) / 0.1330 (YAGO3-10) / 0.22 (YAGO3-10-100) — neighbor-structural augmentation clearly improves scores over plain KG-LLaMA2-13B (0.2682/0.0949/0.16). GPT-4 zero-shot scores only 0.24 on YAGO3-10-100, below the neighbor-augmented KG-LLaMA2-13B (0.22) but above plain KG-LLaMA2-13B.
- **Relation prediction Hits@1 (Table V):** KG-LLaMA-7B achieves 0.7028 (YAGO3-10) / 0.71 (YAGO3-10-100), **outperforming GPT-4 zero-shot (0.56)** and even outperforming the pretrained KG-BERT(b) baseline (0.6816).
- **Qualitative examples (Table VI):** GPT-4/ChatGPT often refuse or hedge ("I cannot verify...", "I don't have enough information...") while fine-tuned KG-LLaMA/KG-ChatGLM directly answer correctly ("Yes, this is true." / "male") — illustrating that prompt format and fine-tuning strongly affect whether an LLM will even attempt the KG-completion-style answer, independent of raw world knowledge.

### Stated limitations
- GPT-4 API access limits forced evaluation on only 100-example subsets for FB13/YAGO3-10, constraining statistical reliability of the ChatGPT/GPT-4 comparisons.
- The entity-prediction task structure is noted as an avenue for future improvement: authors plan to combine structural methods (e.g., TransE candidate pre-selection) with LLM re-ranking rather than relying purely on open-ended text generation.
- Future work explicitly flagged: "explore more effective prompt engineering techniques for LLMs" — implicitly acknowledging that their current textual/triple-to-prompt conversion is not yet optimized.

### Relevance to our topic
Highly relevant as a **method-level KG-LLM evaluation paper** showing that (a) representation choice (plain triple-as-text vs. neighbor-augmented triple-as-text) materially changes scores (entity prediction Hits@1 nearly doubles with neighbor injection), and (b) fine-tuning vs. zero-shot prompting on the *same underlying textual KG representation* produces dramatically different benchmark rankings (raw LLaMA ~15–23% vs. KG-LLaMA ~92–94% triple classification accuracy). This illustrates a core evaluation-methodology concern for our survey: **comparisons between KG-LLM methods can be an artifact of whether/how models are adapted to a given input representation**, not just inherent model capability — directly supporting the project's goal of analyzing how representation choices confound cross-method comparisons on benchmarks.

### Notable papers cited (relevant to KG representation for LLMs / KG-LLM benchmarks)
1. Yao, Mao & Luo, 2019 — **KG-BERT**: "BERT for Knowledge Graph Completion" (arXiv:1909.03193) — the authors' own foundational prior work this paper builds on; first PLM-based triple-as-text framework.
2. Saxena, Kochsiek & Gemulla, 2022 — **KGT5**: "Sequence-to-Sequence Knowledge Graph Completion and Question Answering" — key seq2seq comparator baseline.
3. Chen et al., 2022 — **KG-S2S**: "Knowledge is Flat: A Seq2Seq Generative Framework for Various KG Completion."
4. Wang et al., 2021 — **StAR**: "Structure-augmented Text Representation Learning for Efficient KG Completion."
5. Wang, Zhao, Wei & Liu, 2022 — **SimKGC**: "Simple Contrastive Knowledge Graph Completion with Pre-trained Language Models."
6. Youn & Tagkopoulos, 2023 — **KGLM**: "Integrating Knowledge Graph Structure in Language Models for Link Prediction."
7. Wei et al., 2023 — **KICGPT**: "Large Language Model with Knowledge in Context for Knowledge Graph Completion."
8. Zhu et al., 2023 — "LLMs for Knowledge Graph Construction and Reasoning: Recent Capabilities and Future Opportunities" (relevant survey on LLM+KG).
9. Liu, Tian, Sun & Hu, 2024 — "Finetuning Generative LLMs with Discrimination Instructions for KG Completion" (arXiv:2407.16127) — extends this very paper's approach with structural KG-embedding info.
10. Devlin et al., 2019 — BERT (foundational PLM baseline underlying KG-BERT comparisons).

---

## Cross-paper synthesis (brief)

- **Paper 2 (2402.11541)** is the most directly on-topic empirical study for our project: it isolates *presentation format* (triples vs. meta-paths vs. rule-based NL vs. model-generated NL) as the independent variable on fixed QA benchmarks, with mechanistic (attention-based) explanation, and explicitly warns that format choice and corruption sensitivity can reorder model rankings — a methodological hazard for KG-LLM benchmarking.
- **Paper 3 (2308.13916)** complements this by showing format/representation effects compounded with *training regime* (zero-shot vs. instruction-tuned) on classic KG-completion benchmarks, demonstrating that the same triple-as-text representation yields wildly different scores depending on adaptation — another confound for "KG-LLM method" comparisons.
- **Paper 1 (2510.20345)** provides the broader conceptual/taxonomic backdrop (construction vs. consumption of KGs by LLMs) and points to recent extensions (dynamic/temporal KG memory, multimodal KGs) that could become new "representation formats" worth benchmarking in future work, but offers no direct empirical format-comparison data itself.
