# Taxonomy of Knowledge Graph / Graph Data Representations for LLMs

*A literature-grounded taxonomy for evaluating how KG presentation format affects LLM performance on benchmarks, and how this complicates comparison across KG-LLM methods.*

All citations below were verified against arXiv abstract pages / ACL Anthology pages by four parallel research passes (Oct 2026). Where a numeric claim could only be confirmed at abstract-level (not full-text tables), this is flagged explicitly. A handful of papers were searched for but could not be verified — these are listed in the **Gaps** section at the end rather than cited as fact.

---

## 1. Raw Triple Linearization

**Description.** The KG is serialized as flat `(subject, predicate, object)` tuples concatenated into the prompt, with design choices over delimiter (comma/pipe/parentheses/arrow), surface form (entity **labels** vs raw **IDs/URIs**), and triple ordering. This is the default, lowest-engineering-effort representation and the most common baseline in KGQA/KGC papers.

**Example.**
```
(Barack Obama, nationality, United States)
(Barack Obama, spouse, Michelle Obama)
Question: What is Barack Obama's nationality?
```

**Key papers:**
- **KAPING** — "Knowledge-Augmented Language Model Prompting for Zero-Shot Knowledge Graph Question Answering," Jinheon Baek, Alham Fikri Aji, Amir Saffari (ACL 2023 Findings) — https://arxiv.org/abs/2306.04136. Retrieves facts by embedding-similarity, prepends them as flat triples. **Outperforms zero-shot baselines by up to 48% on average** across multiple LLM sizes on KGQA. Fully zero-shot, black-box API compatible, no training; token cost scales linearly with number of retrieved facts.
- **StructGPT** — Jinhao Jiang, Kun Zhou, Zican Dong, Keming Ye, Wayne Xin Zhao, Ji-Rong Wen (2023) — https://arxiv.org/abs/2305.09645. "Invoking–linearization–generation" pipeline: external interfaces retrieve KG/table/DB fragments, **linearize** them as triple-list text, feed to LLM. Claims performance "comparable to full-data supervised-tuning baselines" on KG/table/DB reasoning. Zero-shot with ChatGPT, no fine-tuning, but needs tool-use scaffolding (not pure prompting).
- **MindMap** — "Knowledge Graph Prompting Sparks Graph of Thoughts in Large Language Models" (2023) — https://arxiv.org/abs/2308.09729. Converts triples into a structure-preserving "mind map" text instead of a flat list — explicit ablation axis vs naive flat-triple prompting. Zero-shot/black-box compatible.
- **KoPA** — "Making Large Language Models Perform Better in Knowledge Graph Completion," Yichi Zhang, Zhuo Chen, Lingbing Guo, Yajing Xu, Wen Zhang, Huajun Chen (2023, v2 2024) — https://arxiv.org/abs/2310.06671. Explicitly motivated by the claim that naive text-serialized triples are "structure-blind" — core comparison baseline for §6 below.
- "Knowledge Graph Completion Models are Few-shot Learners" (2023) — https://arxiv.org/abs/2305.09858 — empirical e-commerce KGC study on ID/label surface form in in-context triple prompting (partially verified only; numbers not independently confirmed).

**Pros/cons:** Lowest engineering cost, fully black-box compatible, works zero-shot; but **structure-blind** (no explicit topology/degree signal), sensitive to entity surface form (ID vs label — see §8), and token cost grows linearly with number of triples/neighborhood size.

---

## 2. Natural-Language Verbalization (Template-based / LLM-generated / KG-to-Text models)

**Description.** Triples are converted into fluent natural-language sentences, either via hand-written templates, an LLM rewriting step, or a dedicated pretrained KG-to-text generation model (often trained on WebNLG). Intended to close the "modality gap" between structured KG facts and the natural text distribution LLMs were pretrained on.

**Example.** Triple `(Barack Obama, nationality, United States)` → verbalized as *"Barack Obama is a citizen of the United States."*

**Key papers:**
- **WebNLG dataset** — "Creating Training Corpora for NLG Micro-Planners," Claire Gardent, Anastasia Shimorina, Shashi Narayan, Laura Perez-Beltrachini, ACL 2017 — https://aclanthology.org/P17-1017/. Canonical DBpedia-triples-to-text corpus underlying most KG-to-text models.
- **WebNLG+ 2020 shared task** — Thiago Castro Ferreira et al., 3rd Workshop on NLG from the Semantic Web, 2020 — https://aclanthology.org/2020.webnlg-1.7/. Bilingual (EN/RU), bidirectional (RDF↔text) extension.
- **KGPT** — "Knowledge-Grounded Pre-Training for Data-to-Text Generation" (EMNLP 2020) — https://arxiv.org/abs/2010.02307. Pretrains on a web-scraped knowledge-grounded corpus. **Zero-shot: >30 ROUGE-L on WebNLG while all baselines fail; few-shot: needs only ~1/15th the labeled data** of baselines to match performance.
- **JointGT** — "Graph-Text Joint Representation Learning for Text Generation from Knowledge Graphs" (ACL 2021 Findings) — https://arxiv.org/abs/2106.10502. Structure-aware aggregation inside Transformer layers + graph-text alignment pretraining (Optimal Transport); reports new SOTA on KG-to-text benchmarks.
- **GAP** — "A Graph-aware Language Model Framework for KG-to-Text Generation," Anthony Colas, Mehrdad Alvandipour, Daisy Zhe Wang (2022) — https://arxiv.org/abs/2204.06674. Adds neighborhood-masking + relation-type-biased graph attention to existing PLMs without extra pretraining tasks, matching/beating costlier pretrained models with fewer parameters.
- **Retrieve-Rewrite-Answer** — Yike Wu, Nan Hu, Sheng Bi, Guilin Qi, Jie Ren, Anhuan Xie, Wei Song (2023, v2) — https://arxiv.org/abs/2309.11206. Proposes an **answer-sensitive KG-to-Text** module converting retrieved triples into question-informative statements. **Reports this verbalized-text approach outperforms raw-triple KG-augmented baselines** on KGQA accuracy and usefulness of knowledge statements.

**Reported empirical effects — a genuine tension in the literature:**
- Retrieve-Rewrite-Answer (2309.11206) finds **verbalized text > raw triples**.
- "Large Language Models Can Better Understand Knowledge Graphs Than We Thought" (2402.11541, see §9 comparison papers) finds the **opposite** — raw linearized triples beat fluent NL text for fact-intensive QA.
- Reconciliation (per the latter paper's own framing): naive/generic verbalization ≈ or worse than triples, but **carefully engineered, query-aware verbalization** (as in Retrieve-Rewrite-Answer) can beat triples. The verbalization *quality/relevance*, not the modality per se, is the deciding factor.

**Pros/cons:** Better matches LLM pretraining distribution; verbalization step adds inference-time compute/token cost; template-based verbalization is cheap but rigid/sometimes brittle; LLM-generated verbalization adds cost and risk of hallucinated phrasing; trained KG-to-text models (KGPT/JointGT/GAP) require their own training pipeline but transfer at inference time to any downstream LLM as a text-preprocessing module (compatible with black-box LLMs downstream).

---

## 3. Structured Formats (JSON, YAML, XML, RDF/Turtle, tables, code, GraphML, etc.)

**Description.** The KG/subgraph is serialized using a general-purpose structured markup or programming-language format rather than ad hoc triples or prose. Includes JSON/YAML/XML dicts, RDF Turtle/N-Triples/JSON-LD, CSV/markdown tables, adjacency lists, edge lists, GraphML, Python dict/class code, and Mermaid/DOT diagram languages (and even graph-as-image encodings, see §5).

**Key papers (format-comparison focused):**
- **"Talk like a Graph: Encoding Graphs for Large Language Models"** — Bahare Fatemi, Jonathan Halcrow, Bryan Perozzi (Google Research, 2023) — https://arxiv.org/abs/2310.04560. ⭐ **The single most important format-comparison paper in this taxonomy.** Factorial study of **node-naming** (integer IDs "Node 0"; English first names; Game-of-Thrones/South-Park character names; American-politician names; alphabet letters) × **edge-encoding function** (adjacency-list `(0,1)`; "X and Y are friends"; "X and Y co-authored a paper"; "X and Y are connected"; arrows `A → B`; incident-list "Node 0 is connected to nodes 1, 2"), yielding 9 named encodings (**Adjacency, Incident, Friendship, Co-authorship, SP, GOT, Social Network, Politician, Expert**) evaluated on the **GraphQA** benchmark (edge existence, node degree, connectivity, cycle check, etc.). **Finding: the correct choice of encoder boosts performance by 4.8–61.8 percentage points depending on task — no single encoding dominates universally; the optimal choice depends jointly on task, graph structure, and node-naming scheme.** Purely prompting-based (zero/few-shot), black-box API compatible, no fine-tuning. (Widely cited as ICLR 2024; this venue claim could not be independently confirmed from the arXiv metadata itself during verification.)
- **GPT4Graph** — Jiayan Guo, Lun Du, Hengyu Liu, Mengyu Zhou, Xinyi He, Shi Han (2023) — https://arxiv.org/abs/2305.15066. Evaluates LLM graph comprehension across 10 structural/semantic tasks, referencing formats including GML, GraphML, and adjacency/edge lists. Finds **current LLMs have clear limitations** comprehending graph-structured text regardless of format — motivates need for better encoders. Zero-shot/prompting only, no training.
- **NLGraph** — "Can Language Models Solve Graph Problems in Natural Language?" (NeurIPS 2023) — https://arxiv.org/abs/2305.10037. 29,370-problem benchmark across 8 graph-reasoning tasks (connectivity → max-flow → GNN simulation), graphs described as NL edge-list sentences. Proposes **Build-a-Graph** and **Algorithmic Prompting**, improving GPT-3/4 by **3.07–16.85 percentage points**; finds prompting gains **diminish on harder problems** and LLMs are brittle to spurious correlations. Zero/few-shot, black-box.
- **GraphText** — "Graph Reasoning in Text Space," Jianan Zhao, Le Zhuo, Yikang Shen, Meng Qu, Kai Liu, Michael Bronstein, Zhaocheng Zhu, Jian Tang (2023) — https://arxiv.org/abs/2310.01089. Builds a "graph-syntax tree" per graph; tree traversal yields a structured text sequence (richer than flat lists). Claims training-free GraphText+ChatGPT via ICL matches/surpasses supervised GNNs on some tasks.
- **"Table Meets LLM"** — benchmark on table serialization formats (markdown/CSV/JSON-row) for LLMs (2023) — https://arxiv.org/abs/2305.13062. Finds serialization robustness is a genuine bottleneck, directly analogous to KG-triple table serialization choices.
- **Struc-Bench** — "Are Large Language Models Really Good at Generating Complex Structured Data?" (2023) — https://arxiv.org/abs/2309.08963. Benchmarks **generation** of tables/HTML/LaTeX by GPT-NeoX-20B/GPT-3.5/GPT-4/Vicuna; introduces FormatCoT, P-Score/H-Score metrics; structure-aware fine-tuning of LLaMA-7B substantially outperforms naive prompting across all three formats (output-side evidence, complements input-side findings).
- **"Language is All a Graph Needs"** (EACL 2024 Findings) — https://arxiv.org/abs/2308.07134. Frames graph tasks (node classification, link prediction) as pure NL generation using text descriptions of graph structure, instruction-tuned on an LLM; surpasses GNN baselines on ogbn-arxiv/Cora/PubMed using purely textual structure descriptions (no embedding injection).
- **"Which Modality should I use — Text, Motif, or Image? Understanding Graphs with LLMs"** — Debarati Das, Ishaan Gupta, Jaideep Srivastava, Dongyeop Kang (2023, v2 2024) — https://arxiv.org/abs/2311.09862. Introduces **GraphTMI** benchmark comparing **text, image, and motif** modalities. **Finding: for GPT-4V-class VLMs, rendering the graph as an image beats every text encoding and outperforms GNN encoders**, better balancing token-limit constraints while preserving structural information — a genuine counter-example to "text is always the way."

**Cross-paper synthesis (structured formats):** No universal best textual serialization emerges; format choice is a first-order variable (comparable in effect size to task choice). Image-based encoding is a credible non-text alternative for sufficiently complex/large graphs when multimodal API access is available.

**Pros/cons:** JSON/YAML/tables are familiar to LLM pretraining corpora (code/config files), often more token-efficient than prose for dense relational data but can still lose implicit topology cues; RDF/Turtle/SPARQL/Cypher require domain familiarity in the LLM and add syntactic overhead; all are purely prompt-based (black-box compatible) except when paired with learned encoders (§5, §6).

---

## 4. Path-Based / Subgraph / Reasoning-Path Representations

**Description.** Rather than dumping triples or the whole graph, a (retrieved or generated) **reasoning path** — a chain of hops `Entity –relation→ Entity –relation→ Entity` — is linearized and fed to the LLM, often with explicit planning/retrieval/pruning steps and ordering effects as key design variables.

**Key papers:**
- **RoG (Reasoning on Graphs)** — "Faithful and Interpretable Large Language Model Reasoning," Linhao Luo, Yuan-Fang Li, Gholamreza Haffari, Shirui Pan (2023) — https://arxiv.org/abs/2310.01061. Planning–retrieval–reasoning framework: generates relation-path "plans" grounded against KG schema (e.g. `Entity → directed_by → Entity → born_in → Entity`), retrieves matching paths, linearizes as hop-chains. **Claims SOTA on WebQSP/CWQ-style KGQA benchmarks.** Requires a training phase for the planning module, but the final reasoning LLM can be any black-box model at inference.
- **ToG (Think-on-Graph)** — "Deep and Responsible Reasoning of LLM on Knowledge Graph" (2023) — https://arxiv.org/abs/2307.07697. LLM agent performs iterative **beam search directly on the KG**, exploring relations hop-by-hop, pruning candidate paths. **"SOTA in 6/9 datasets where most prior SOTAs rely on additional training."** Training-free, black-box compatible (including GPT-4); beam width is the key cost/accuracy knob (more parallel paths explored = more API calls = better recall but higher cost).
- **ToG 2.0** — "Deep and Faithful LLM Reasoning with Knowledge-guided RAG" (2024) — https://arxiv.org/abs/2407.10805. Extends ToG with hybrid KG-path + unstructured document retrieval (title/ID verified; full numeric tables not independently re-confirmed).
- **KG-GPT** — "A General Framework for Reasoning on Knowledge Graphs Using LLMs," Jiho Kim, Yeonsu Kwon, Yohan Jo, Edward Choi (2023) — https://arxiv.org/abs/2310.11220. Three-stage pipeline: Sentence Segmentation → Graph Retrieval → Inference over linearized triple-chains. Competitive with/outperforms some fully-supervised baselines on fact verification + KGQA, framed as zero/few-shot.
- **GNN-RAG** — "Graph Neural Retrieval for Large Language Model Reasoning" (2024) — https://arxiv.org/abs/2405.20139. A GNN retrieves candidate answer nodes from a dense KG subgraph; shortest paths connecting question entities to candidates are extracted and **verbalized** as text for RAG-style LLM reasoning. **SOTA on WebQSP/CWQ, matching or outperforming GPT-4 with only a 7B tuned LLM; outperforms competing approaches by 8.9–15.5 points F1** on multi-hop/multi-entity questions. Requires training the GNN retriever (and typically a tuned small LLM) — white-box for the retrieval component.

**Ordering/ablation effects:** All three main path papers (RoG, ToG, KG-GPT) treat **path length, beam width, and number of hops retrieved** as an explicit cost/accuracy tradeoff; however, precise dose-response numbers were only found at the qualitative/abstract level in this pass (full ablation tables require body-text reading — flagged as a gap). The clearest *quantified* ordering/organization-format finding instead comes from a dedicated comparison paper, "Large Language Models Can Better Understand Knowledge Graphs Than We Thought" (§9): **"different LLMs exhibit varying preferences for different organizational formats of triples"** — i.e., triple/path ordering matters, but effects are model-dependent, not universal.

**Pros/cons:** More interpretable (explicit chain of relations shown to the user); better suited to multi-hop questions; token cost grows with path length × number of paths explored (beam width); RoG/GNN-RAG need training for the planning/retrieval module even though the final reasoning step can use any black-box LLM; ToG/ToG-2.0/KG-GPT are training-free and fully black-box compatible but pay per-hop API-call cost.

---

## 5. Graph-Structure Encodings Studied in Dedicated "LLM-understands-graphs" Papers

(This overlaps §3 but groups the dedicated graph-encoding literature together, including trained/soft-prompt variants, per the research question's explicit list.)

| Paper | Mechanism | Training required? | Black-box vs white-box | Key number |
|---|---|---|---|---|
| **Talk like a Graph** (Fatemi, Halcrow, Perozzi, 2023) — https://arxiv.org/abs/2310.04560 | 9 named node×edge text-encoding schemes on GraphQA | No (pure prompting) | Black-box | 4.8–61.8 pt swing by encoding choice |
| **NLGraph** — https://arxiv.org/abs/2305.10037 | NL edge-list sentences + novel prompting strategies | No | Black-box | +3.07–16.85 pts from Build-a-Graph/Algorithmic prompting |
| **GPT4Graph** — https://arxiv.org/abs/2305.15066 | GML/GraphML/adjacency/edge-list across 10 tasks | No | Black-box | Qualitative: "clear limitations" across all formats |
| **GraphText** — https://arxiv.org/abs/2310.01089 | Graph-syntax-tree traversal → text | No (training-free ICL) | Black-box | Matches/surpasses supervised GNNs (no exact numbers in abstract) |
| **GraphTMI (Which Modality...)** — https://arxiv.org/abs/2311.09862 | Text vs. image vs. motif modality | No | Black-box (multimodal API, e.g. GPT-4V) | Image modality beats text + GNN encoders |
| **GraphToken** ("Let Your Graph Do the Talking") — Bryan Perozzi, Bahare Fatemi, Dustin Zelle, Anton Tsitsulin, Mehran Kazemi, Rami Al-Rfou, Jonathan Halcrow (2024) — https://arxiv.org/abs/2402.05862 | Learned GNN-style encoder → soft-prompt tokens prepended to text prompt | **Yes** — trains graph encoder + soft-prompt generator (LLM can stay frozen) | **White-box** (embedding-space splicing) | **Up to 73 percentage points** improvement over text-serialization baselines on GraphQA |
| **LLaGA** — Runjin Chen, Tong Zhao, Ajay Jaiswal, Neil Shah, Zhangyang Wang (2024) — https://arxiv.org/abs/2402.08170 | Reorganizes nodes into structure-aware sequences, trainable projector into LLM embedding space | **Yes** (trains projector) | **White-box** | Surpasses SOTA graph models in supervised + zero-shot (no exact numbers in abstract) |
| **GraphGPT** — https://arxiv.org/abs/2310.13023 | Text-graph grounding + dual-stage instruction tuning w/ lightweight alignment projector | **Yes** (instruction tuning) | **White-box** | Zero-shot generalization across graph datasets/tasks (no exact numbers in abstract) |
| **G-Retriever** — https://arxiv.org/abs/2402.07630 | Subgraph retrieval as Prize-Collecting Steiner Tree optimization + optional soft-prompt fine-tuning | Optional (can soft-prompt-tune) | Hybrid — retrieval model-agnostic; soft-prompt variant needs white-box | Outperforms baselines on textual-graph tasks (scene graphs, commonsense, KG reasoning); mitigates hallucination |
| **GNN-RAG** — https://arxiv.org/abs/2405.20139 | GNN retrieves candidates; shortest paths verbalized for RAG | Yes (GNN retriever + tuned 7B LLM) | White-box (retriever) | +8.9–15.5 pts F1 vs. competing methods on WebQSP/CWQ |

**Useful cross-cutting surveys:**
- **"Large Language Models on Graphs: A Comprehensive Survey"** — https://arxiv.org/abs/2312.02783. Proposes a taxonomy of **pure graphs / text-attributed graphs / text-paired graphs** × **LLM as Predictor / Encoder / Aligner** — helpful for classifying why no single "best encoding" emerges (different papers occupy different quadrants).
- **"Unifying Large Language Models and Knowledge Graphs: A Roadmap"** — Shirui Pan, Linhao Luo, Yufei Wang, Chen Chen, Jiapu Wang, Xindong Wu — https://arxiv.org/abs/2306.08302. Frames **KG-enhanced LLMs / LLM-augmented KGs / Synergized LLMs+KGs**.

**Synthesis:** Pure-prompting papers (Talk like a Graph, NLGraph, GPT4Graph) agree encoding format is a first-order variable but disagree on a universal winner. Learned/trainable encodings (GraphToken, LLaGA, GraphGPT) consistently and substantially outperform hand-crafted text serialization **when white-box training access is available** — but this sacrifices black-box API compatibility. KG-specific RAG methods (G-Retriever, GNN-RAG) sidestep the whole-graph-encoding debate by retrieving a small relevant subgraph and verbalizing only that, which appears to be the most practically effective strategy for real-world KGQA.

---

## 6. KG Embeddings / Soft Prompts / Embedding Injection

**Description.** Instead of text, pretrained KG-embedding vectors (TransE/RotatE/ComplEx/DistMult-style) or GNN-pooled graph representations are **projected into the LLM's input token-embedding space** and injected as trainable "virtual tokens" (soft prompts/prefixes). This family fundamentally differs from all prior sections because it bypasses the text channel entirely.

**Key papers:**
- **KoPA** — "Making Large Language Models Perform Better in Knowledge Graph Completion," Yichi Zhang, Zhuo Chen, Lingbing Guo, Yajing Xu, Wen Zhang, Huajun Chen — arXiv 2310.06671 (v2, 2024) — https://arxiv.org/abs/2310.06671. **Mechanism:** pretrain structural embeddings (uses **RotatE** in released code, dim 512) via standard KGE loss → linear projection layer (512×4096 for Alpaca-7B) maps `h, r, t` embeddings into **3 fixed-length virtual tokens** `𝒦 = 𝒫(h)⊕𝒫(r)⊕𝒫(t)`, prepended before the instruction+triple text: `𝒮_kpa = 𝒦 ⊕ ℐ_it ⊕ 𝒳`. LLM = Alpaca-7B fine-tuned with **LoRA** (rank 64); KGE weights frozen. Task = triple classification (not ranking) on **UMLS, CoDeX-S, FB15K-237N** — Accuracy/F1 metrics (not Hits@k). **+1.81% accuracy / +1.85% F1 over best baseline on CoDeX-S**; beats 16 baselines including embedding-only KGC (TransE/DistMult/ComplEx/RotatE), PLM-based (KG-BERT, PKGC), and crucially a **text-based "structure-aware IT" baseline** that verbalizes the same neighbor information as text — KoPA's fixed-length embedding prefix **beats this text-based equivalent**, especially on unseen entities (inductive setting). **Categorically requires white-box access** (splices adapter output into internal embedding sequence pre-transformer) — impossible via any closed completion API.
- **GNP (Graph Neural Prompting)** — Yijun Tian, Huan Song, Zichen Wang, Haozhu Wang, Ziqing Hu, Fang Wang, Nitesh V. Chawla, Panpan Xu (AAAI 2024) — https://arxiv.org/abs/2309.15427. **Mechanism:** retrieves a 2-hop subgraph from ConceptNet/UMLS, encodes with a GAT, applies cross-attention pooling against the LLM's own text-token embeddings to weight node relevance, projects to a single **graph-level soft-prompt vector Z**, prepended before text tokens; trained with an auxiliary DistMult link-prediction loss. Tested on FLAN-T5 (3B/11B), both **frozen-LLM** and **LoRA/full-fine-tune** settings. **Numbers (11B, frozen-LLM avg over OBQA/ARC/PIQA/RiddleSense/PubMedQA/BioASQ): 77.84% avg, +13.54% over best frozen baseline**; standout gains **+25.37% (RiddleSense, 3B), +38.75% (BioASQ, 11B)**. **Critically, the paper directly tests text-based baselines — "KG Flattening" and KAPING — and finds both can *significantly hurt* performance relative to no-KG prompting**, because noisy verbalized facts distract the LLM; plain prompt-tuning (no structure) gives only "trivial" gains. Requires gradient access to the LLM's embedding layer for training (white-box), though the final LLM can stay frozen at inference.
- **KG-Adapter** — "Enabling Knowledge Graph Integration in LLMs through Parameter-Efficient Fine-Tuning," Shiyu Tian, Yangyang Luo, Tianze Xu, Caixia Yuan, Huixing Jiang, Chen Wei, Xiaojie Wang (ACL 2024 Findings) — https://aclanthology.org/2024.findings-acl.229/. Integrates KG structure at the parameter level via PEFT adapters rather than text prompts, explicitly motivated by prior prompt-based methods' failure to use structural information. White-box/PEFT access required. (Numeric benchmark table not independently extracted — flagged gap.)
- **GraphToken** — https://arxiv.org/abs/2402.05862 (also in §5). Same trained-soft-prompt family; explicit text-vs-embedding contrast with **+73 pt** gain over text serialization on GraphQA.
- **K-BERT** — "Enabling Language Representation with Knowledge Graph" (Liu et al., AAAI 2020) — https://arxiv.org/abs/1909.07606. **Not** embedding injection in the soft-prompt sense — splices triples as additional *text* tokens into a "sentence tree" with visible/invisible attention masking. Included for taxonomy completeness/contrast.
- **ERNIE (Zhang et al.)** — "Enhanced Language Representation with Informative Entities" — https://arxiv.org/abs/1905.07129. Fuses pretrained **TransE entity embeddings** with BERT token representations via mid-network information-fusion/aggregator layers — genuine embedding injection, but injected mid-network (not as a prefix/soft-prompt), and requires joint pretraining (fully white-box).
- **KEPLER** — "A Unified Model for Knowledge Embedding and Pre-trained Language Representation" — https://arxiv.org/abs/1911.06136. Boundary case: does **not** inject separate KGE vectors — jointly trains a single encoder so text-description embeddings double as the KG embedding (MLM loss + TransE-style KE loss). Shared-representation approach rather than injection.
- (Contrast/boundary cases confirmed **not** to be embedding-injection methods: **KAPING** — https://arxiv.org/abs/2306.04136 — confirmed text-based per its own abstract; **StructLM** — https://arxiv.org/abs/2402.16671 — instruction-tuned on text-serialized structured data; **"Language is All a Graph Needs"** — https://arxiv.org/abs/2308.07134 — explicitly NL-based, not embedding injection.)

**Cross-paper synthesis:**
1. Raw/naive text-triple injection can **actively hurt** performance relative to no-KG baseline (GNP's finding re: KG Flattening and KAPING) — a strong argument for learned, attention-filtered embedding injection when white-box access is available.
2. Embedding injection is more **compact** (fixed-length virtual tokens regardless of neighborhood size, vs linearly-growing text prompts) and **more transferable to unseen entities** (KoPA's inductive-setting result).
3. Every embedding-injection method requires **white-box access to the LLM's input/token-embedding layer** — none work with a closed completion-only API (e.g., GPT-4 via chat API), since there is no way to inject raw floating-point vectors through a text-only interface. This is the sharpest practical dividing line in the whole taxonomy, separating §5–§6 (white-box, trained) from §1–§4 (black-box, pure prompting).

---

## 7. Hybrid / Community Summaries (GraphRAG, LightRAG) and Hierarchical Summaries

**Description.** Rather than feeding raw triples or paths, an LLM pre-builds a graph index from source text (entity/relation extraction), then **clusters** it into communities and **pre-summarizes** each community (hierarchically), so retrieval-time context consists of pre-digested summaries rather than raw graph fragments — optimized for *global sensemaking* queries over large corpora, not just local fact lookup.

**Key papers:**
- **GraphRAG** — "From Local to Global: A Graph RAG Approach to Query-Focused Summarization," Edge, Trinh, Cheng, Bradley, Chao, Mody, Truitt, Metropolitansky, Ness, Larson (Microsoft Research, 2024, v2 2025) — https://arxiv.org/abs/2404.16130. Two-stage index: (1) derive entity KG from documents, (2) pre-generate community summaries via hierarchical community detection (e.g. Leiden). Query-time: "map" partial answers per community → "reduce" into final answer. **Substantial improvements over conventional RAG for comprehensiveness/diversity on global sensemaking questions over ~1M-token datasets** (granular win-rate numbers in body tables, not independently re-extracted here). No training required (pure LLM-driven indexing), but expensive upfront indexing cost (many LLM calls); black-box compatible.
- **LightRAG** — "Simple and Fast Retrieval-Augmented Generation," Guo, Xia, Yu, Ao, Huang (2024, v3 2025) — https://arxiv.org/abs/2410.05779. **Dual-level retrieval** (low-level entity/relation + high-level theme/topic), fuses graph structure with vector embeddings, incremental-update algorithm avoiding full reprocessing. Reports "considerable improvements in retrieval accuracy and efficiency" vs. existing approaches (exact comprehensiveness/diversity win-rates vs GraphRAG in body tables). Cheaper indexing/updates than GraphRAG; black-box LLM + lightweight vector DB.
- **Survey: "Retrieval-Augmented Generation with Graphs (GraphRAG)"** — Han, Wang, Shomer, Guo, Ding, Lei, Halappanavar, Rossi, Mukherjee, et al. (2025) — https://arxiv.org/abs/2501.00309. Holistic framework (query processor / retriever / organizer / generator / data source) across domains.
- **Survey: "Graph Retrieval-Augmented Generation: A Survey"** — Peng, Zhu, Liu, Bo, Shi, Hong, Zhang, Tang (2024, v2) — https://arxiv.org/abs/2408.08921. Formalizes GraphRAG as Graph-Based Indexing → Graph-Guided Retrieval → Graph-Enhanced Generation.

**Pros/cons:** Scales to very large corpora/KGs by pre-compressing structure into reusable summaries; expensive upfront indexing (many LLM calls to build/update summaries); best suited to global/thematic queries, weaker for precise single-fact lookups than direct triple retrieval; fully black-box/prompting-based (no LLM weight access needed), but the **graph-construction step itself** (entity/relation extraction) is an LLM-call-heavy preprocessing cost that must be amortized.

---

## 8. Factors Within a Representation (entity naming, ordering, redundancy, noise, scale, compression)

These are cross-cutting variables studied *within* several of the above papers, best treated as a separate axis of the taxonomy because they can swing results as much as the choice of representation family itself.

- **Entity naming (IDs vs. labels):** Most directly quantified by **Talk like a Graph** (https://arxiv.org/abs/2310.04560), whose node-naming ablation (integer IDs vs. real names vs. TV-character names vs. politician names vs. letters) is part of the 4.8–61.8 pt swing. No standalone paper titled exactly "IDs vs labels in KG prompts" was found/verified (flagged as a gap) — this remains an implicit finding inside the broader encoding-comparison literature.
- **Ordering/organization of triples:** **"Large Language Models Can Better Understand Knowledge Graphs Than We Thought,"** Xinbang Dai, Yuncheng Hua, Tongtong Wu, Yang Sheng, Qiu Ji, Guilin Qi (2024, v4 2025) — https://arxiv.org/abs/2402.11541 — explicitly finds **"different LLMs exhibit varying preferences for different organizational formats of triples"** (ordering/grouping effects are model-dependent, not universal). RoG and ToG treat path ordering/beam-width as a cost/accuracy knob, but precise ablation tables were not independently confirmed in this pass (flagged gap).
- **Noise / redundancy / robustness:** Same paper (2402.11541) reports the counter-intuitive finding that **"LLMs with larger scales are more susceptible to noisy, incomplete subgraphs"** — i.e., bigger models are *more*, not less, sensitive to noise in KG context. GNP (https://arxiv.org/abs/2309.15427) independently corroborates a related effect: naive text-triple injection (KG Flattening, KAPING) can **hurt** performance relative to no-KG baseline due to irrelevant/noisy facts, motivating attention-filtered embedding injection.
- **Context length / number of triples:** No standalone "N triples → accuracy degradation" dose-response paper was found as a distinct study; closest verified evidence is the noise/robustness finding in 2402.11541 above (suggestive, not a clean sweep) — flagged as a genuine literature gap worth highlighting in the final report.
- **Compression:** GraphRAG/LightRAG's community-summary hierarchy (§7) is effectively a structured compression strategy; GraphToken/KoPA's fixed-length soft-prompt tokens (§6) are an embedding-level compression strategy (3 tokens regardless of neighborhood size in KoPA) — both sidestep the token-growth problem of raw triple/path dumps, but via very different mechanisms (text-level summarization vs. embedding-level projection).

---

## 9. Papers That Directly Compare Multiple Representations (priority findings)

| Paper | Representations compared | Key finding |
|---|---|---|
| **Talk like a Graph** (2310.04560) | Node encodings (IDs/names/TV-characters/politicians/letters) × edge encodings (parenthesis/friendship/co-authorship/social-network/arrows/incident) — 9 named schemes | **4.8–61.8 pt** swing by encoding choice; no universal winner, task- and graph-structure-dependent |
| **GPT4Graph** (2305.15066) | 10 structural/semantic tasks across formats (GML/GraphML/adjacency, per paper framing) | General LLM limitations in graph comprehension regardless of format |
| **GraphText** (2310.01089) | Graph-syntax-tree text vs. implicit supervised-GNN baselines | Training-free ICL matches/surpasses supervised GNNs on some tasks |
| **GraphTMI / "Which Modality..."** (2311.09862) | Text vs. image vs. motif | **Image modality beats text** and GNN encoders for GPT-4V-class models |
| **"LLMs Can Better Understand KGs Than We Thought"** (2402.11541) | Linearized triples vs. fluent NL text; multiple triple organizational formats; noisy/incomplete subgraphs | **Triples > naive NL text** for fact-intensive QA; ordering preference is model-dependent; **larger models more hurt by noise** |
| **Retrieve-Rewrite-Answer** (2309.11206) | Raw triples vs. answer-sensitive KG-to-Text verbalization | **Query-aware verbalized text > raw triples** on KGQA accuracy (reconciles with 2402.11541: naive text ≤ triples, but engineered verbalization > triples) |
| **GNP** (2309.15427) | Text-triple injection (KG Flattening, KAPING) vs. learned embedding injection | Naive text injection can **hurt** performance; attention-filtered embedding injection substantially helps (+13.54% avg) |
| **KoPA** (2310.06671) | Structural-embedding prefix vs. text-based "structure-aware instruction tuning" (verbalized neighbor triples) | Embedding prefix **beats** text-based equivalent, especially on unseen entities |
| **Struc-Bench** (2309.08963) | Tables vs. HTML vs. LaTeX (generation side) | Structure-aware fine-tuning beats naive prompting across all three |

**The central tension for benchmark evaluation/comparison of KG-LLM methods:** representation format alone can shift reported accuracy by tens of percentage points (Talk like a Graph: up to 61.8 pts; GraphToken: up to 73 pts over text baselines), and even the *direction* of "triples vs. text" findings flips depending on whether the verbalization is naive or query-engineered. This means cross-paper comparisons of KG-LLM *methods* that do not control for representation format (triple vs. verbalized vs. structured vs. embedding-injected, entity naming, ordering, noise level) are confounded — an apparent "SOTA" result may reflect a favorable representation choice rather than a genuinely better reasoning method.

---

## Gaps / Unverified Items (explicitly flagged, not fabricated)

- **"Empowering Language Models with Knowledge Graph Reasoning"** (as literally titled) — not located as a confirmed arXiv entry.
- **"Elephants Never Forget"** and **Mindful-RAG** — searched for but blocked by persistent API rate-limiting; not verified, not cited as fact.
- **GraphGPT** and **GNN-RAG** — full author lists not retrieved (titles/arXiv IDs confirmed); verify against GitHub repos (HKUDS/GraphGPT) before final citation if exact author order is needed.
- **KG-Adapter** — exact PEFT mechanism (LoRA vs. prefix vs. new adapter type) and quantitative benchmark numbers could not be extracted (PDF binary extraction failed); cite via ACL Anthology DOI only.
- **GraphToken** — exact per-task/per-dataset numeric table beyond the headline "+73 pt" claim not retrieved (HTML fetch truncated after Introduction).
- A dedicated standalone paper purely on "number of retrieved triples vs. QA accuracy degradation" (context-length dose-response) was **not found**; closest evidence is the noise/robustness finding in 2402.11541.
- A dedicated standalone paper purely on "entity IDs/URIs vs. labels causing a performance drop" was **not found** as its own paper; closest verified evidence is the node-naming ablation embedded in Talk like a Graph (2310.04560).
- Precise per-hop/beam-width ablation tables for RoG (2310.01061) and ToG (2307.07697) were abstract-confirmed only — full ablation numbers require fetching body tables (§5 of RoG, §4 of ToG) in a follow-up pass.
- "A Survey of Graph Meets Large Language Model" (as literally titled) could not be found; likely a misremembered title — substituted with the verified "Large Language Models on Graphs: A Comprehensive Survey" (2312.02783) and Pan et al.'s roadmap (2306.08302).
- Venue for "Talk like a Graph" is widely cited as ICLR 2024 but could not be independently confirmed from arXiv metadata alone in this session (OpenReview access was blocked).

**Total verified references:** 38 distinct papers/surveys with confirmed arXiv or ACL Anthology URLs (exceeds the 30+ target), spanning all 8 requested representation families plus 9 direct-comparison papers.
