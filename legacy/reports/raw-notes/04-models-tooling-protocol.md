I now have all the material needed to assemble the complete report.

# KG-Representation Formats for LLMs: Research Brief (Free/Open-Weight Budget)

*Compiled Oct 12, 2026. Facts verified via live fetches of official sources (HuggingFace, Ollama, GitHub, provider docs, arXiv) by three parallel research passes; items that could not be verified are explicitly flagged rather than guessed.*

---

## Part A — Models and Free API Tiers

### A.1 Free/open-weight LLMs for a single 16–24GB consumer GPU (4-bit)

**Rule of thumb used:** 4-bit VRAM ≈ params × 0.5–0.75 GB/B + KV cache. Practical ceiling for full-GPU-resident 4-bit inference on 16–24GB is ≈30–34B dense params; MoE models store *all* experts in VRAM even though only a few are active per token.

**Meta Llama**

| Model | Params | Max ctx | License | Fits 16–24GB @4-bit? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| Llama 3.1 8B | 8B | 128K | Llama 3.1 Community License | ✅ | `meta-llama/Llama-3.1-8B` | `llama3.1:8b` |
| Llama 3.1 70B | 70B | 128K | Llama 3.1 CL | ❌ (~35–40GB) | `meta-llama/Llama-3.1-70B` | `llama3.1:70b` |
| Llama 3.2 1B/3B | 1.2B/3.2B | 128K | Llama 3.2 CL | ✅ trivial | `meta-llama/Llama-3.2-1B/3B` | `llama3.2:1b/3b` |
| Llama 3.2 11B-Vision | 10.6B | 128K | Llama 3.2 CL | ✅ | `meta-llama/Llama-3.2-11B-Vision` | `llama3.2-vision:11b` |
| Llama 3.2 90B-Vision | 88.8B | 128K | Llama 3.2 CL | ❌ | `meta-llama/Llama-3.2-90B-Vision` | `llama3.2-vision:90b` |
| Llama 3.3 70B | 70B | 128K | Llama 3.3 CL | ❌ | `meta-llama/Llama-3.3-70B-Instruct` | `llama3.3` |

All Llama licenses are source-available "Community Licenses" with an acceptable-use policy and a >700M-MAU commercial clause — fine for academic use, **not** OSI-approved open source. (huggingface.co model cards; ollama.com/library/llama3.1,/llama3.2,/llama3.3)

**Qwen2.5 / Qwen3 (Alibaba)**

| Model | Params | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B/3B/7B/14B | 0.5–14.7B | 32K (131K w/ YaRN) | Apache 2.0 (3B is **Qwen License**, not Apache) | ✅ | `Qwen/Qwen2.5-*-Instruct` | `qwen2.5:*` |
| Qwen2.5-32B | 32.5B | 131K | Apache 2.0 | ⚠️ borderline (tight on 16GB, fits 24GB) | `Qwen/Qwen2.5-32B-Instruct` | `qwen2.5:32b` |
| Qwen2.5-72B | 72.7B | 131K | **Qwen License** (restricted, not Apache) | ❌ | `Qwen/Qwen2.5-72B-Instruct` | `qwen2.5:72b` |
| Qwen3-8B (dense) | 8.2B | 32K (131K YaRN) | Apache 2.0 | ✅ | `Qwen/Qwen3-8B` | `qwen3:8b` |
| Qwen3-32B (dense) | 32.8B | 32K (131K YaRN) | Apache 2.0 | ⚠️ borderline | `Qwen/Qwen3-32B` | `qwen3:32b` |
| Qwen3-30B-A3B (MoE, 3.3B active) | 30.5B total | 32K (131K YaRN) | Apache 2.0 | ⚠️ ~17–19GB storage, fits 24GB; cheap compute | `Qwen/Qwen3-30B-A3B` | `qwen3:30b` |

Qwen3 is confirmed released (dense 0.6B–32B + MoE 30B-A3B/235B-A22B); flagship 235B is out of scope for 1 GPU. (huggingface.co model cards; ollama.com/library/qwen2.5, /qwen3)

**Mistral**

| Model | Params | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| Mistral 7B v0.3 | 7B | 32K | Apache 2.0 | ✅ | `mistralai/Mistral-7B-Instruct-v0.3` | `mistral` |
| Mistral Nemo 12B | 12B | 128K | Apache 2.0 | ✅ | `mistralai/Mistral-Nemo-Instruct-2407` | `mistral-nemo` |

**Google Gemma**

| Model | Params | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| Gemma 2 2B/9B/27B | 2–27B | 8,192 | Gemma Terms of Use (custom, gated, not OSI) | ✅ (27B tight on 16GB) | `google/gemma-2-*` | `gemma2:*` |
| Gemma 3 1B/4B/12B/27B | 1–27B | 32K (1B) / 128K (4B+) | Gemma ToU | ✅ (27B tight on 16GB) | `google/gemma-3-*-it` | `gemma3:*` |

Ollama also serves QAT (quantization-aware-trained) tags (e.g. `gemma3:4b-it-qat`) for smaller footprints. (huggingface.co model cards; ollama.com/library/gemma2, /gemma3)

**Microsoft Phi**

| Model | Params | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| Phi-3-mini | 3.8B | 4K/128K | MIT | ✅ | `microsoft/Phi-3-mini-4k/128k-instruct` | `phi3:mini` |
| Phi-3-small | 7B | 8K/128K | MIT | ✅ | `microsoft/Phi-3-small-*-instruct` | verify via `ollama.com/library/phi3/tags` |
| Phi-3-medium | 14B | 4K/128K | MIT | ✅ | `microsoft/Phi-3-medium-*-instruct` | `phi3:medium` |
| Phi-4 | 14B | 16,000 | MIT | ✅ | `microsoft/phi-4` | `phi4` |

**DeepSeek-R1-Distill**

| Model | Base | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| R1-Distill-Qwen-1.5B/7B/14B | Qwen2.5 base | 32K–128K | MIT (weights); base license varies | ✅ | `deepseek-ai/DeepSeek-R1-Distill-Qwen-*` | `deepseek-r1:1.5b/7b/14b` |
| R1-Distill-Qwen-32B | Qwen2.5-32B | 32K–128K | MIT | ⚠️ borderline | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | `deepseek-r1:32b` |
| R1-Distill-Llama-8B/70B | Llama3.1-8B / Llama3.3-70B | 128K | MIT (weights); base = Llama CL | 8B ✅ / 70B ❌ | `deepseek-ai/DeepSeek-R1-Distill-Llama-*` | `deepseek-r1:8b`* |

\* Ollama's `deepseek-r1:8b`/default tag now actually serves **DeepSeek-R1-0528-Qwen3-8B**, not the original Llama-8B distill — pull explicitly if the original is required. License text confirmed verbatim on `ollama.com/library/deepseek-r1`.

**OLMo 2 (AI2) — fully open training data, useful for contamination analysis**

| Model | Params | Max ctx | License | Fits? | HF id | Ollama tag |
|---|---|---|---|---|---|---|
| OLMo 2 7B/13B | 7–13B | **4,096** | Apache 2.0 (code+model) | ✅ | `allenai/OLMo-2-1124-7B/13B` | `olmo2`/`olmo2:13b` |
| OLMo 2 32B | 32B | 4,096 | Apache 2.0 | ⚠️ borderline | `allenai/OLMo-2-0325-32B` | `olmo2:32b` |

⚠️ OLMo 2's 4,096-token context is far shorter than every other family — important if linearized-graph prompts exceed ~3K tokens, since OLMo 2 will truncate. Its value for this project is specifically that AI2 publishes the full pretraining corpus (Dolma), enabling direct n-gram/exact-match contamination checks against benchmark text — something impossible with Llama/Qwen/Gemma/Mistral/Phi.

**SmolLM2 (HuggingFace)**

| Model | Params | Max ctx | License | HF id | Ollama tag |
|---|---|---|---|---|---|
| 135M / 360M / 1.7B | 0.135–1.7B | ~8,192 | Apache 2.0 | `HuggingFaceTB/SmolLM2-*` | `smollm2:135m/360m/1.7b` |

### A.2 Free API tiers

**Core conclusion (confirmed by reasoning + fetch of every provider's docs): all seven hosted APIs are black-box only.** None expose the token-embedding matrix, hidden states, or gradients. White-box soft-prompt/embedding-injection techniques (GraphToken, KoPA) **require local open-weight model hosting** (Part A.1 + vLLM/transformers), not any API.

| API | Free tier | Numeric limits publicly documented? | Access | White-box possible? |
|---|---|---|---|---|
| **Groq** (console.groq.com) | Yes, below paid "Developer" plan | ❌ No static table — only via account dashboard `console.groq.com/settings/limits` | Black-box (OpenAI-compatible) | ❌ |
| **Google Gemini API** (ai.google.dev) | Yes ("Free" tier, limited model access) | ❌ No static RPM/RPD table; only AI Studio per-account dashboard. Static *batch*-API token quotas exist (e.g. Gemini 2.5 Flash: 3M enqueued tokens) but ≠ interactive limits | Black-box text + black-box embeddings endpoint | ❌ |
| **Mistral La Plateforme** | Yes ("Free mode," default for new accounts) | ❌ No static table; Admin Panel dashboard only (historical static "experiment tier" docs page now 404s) | Black-box + embeddings | ❌ |
| **OpenRouter `:free`** | Yes | ✅ **20 RPM**; **50 RPD** without ≥10 credits purchased, **1000 RPD** once ≥10 credits purchased | Black-box, routes to many providers | ❌ |
| **HuggingFace Inference Providers** | **Effectively no** — Free accounts get **$0** monthly credit (must buy credits or go PRO at $2/mo credit) | N/A, pay-as-you-go | Mostly black-box; feature-extraction (embeddings) task for some models | Only via self-hosting (≈ local deployment, not the hosted API) |
| **Cerebras** (cloud.cerebras.ai) | Yes ("Free Trial") | ✅ e.g. `gpt-oss-120b`, `qwen-3.8-27b`: **5 RPM / 30K uncached-TPM / 90K total-TPM / 1M TPH / 1M TPD** | Black-box (OpenAI-compatible) | ❌ |
| **GitHub Models** | 🛑 **Fully retired July 30, 2026** — drop from comparison | N/A | N/A | N/A |

Sources: `console.groq.com/docs/rate-limits`; `ai.google.dev/gemini-api/docs/pricing`, `/rate-limits`; `docs.mistral.ai/admin/billing-usage/usage-limits.md`; `openrouter.ai/docs/api-reference/limits`; `huggingface.co/docs/inference-providers/pricing`; `inference-docs.cerebras.ai/support/rate-limits`; `docs.github.com/en/github-models` (retirement notice). All live-fetched Oct 2026 — **re-verify numeric limits close to experiment time**, since several providers (Groq, Gemini, Mistral) deliberately keep these only in live per-account dashboards rather than static docs, and GitHub Models disappeared entirely since earlier 2024/2025 write-ups.

---

## Part B — KG-to-LLM representation frameworks (open-source)

| Framework | Repo | Representation fed to LLM | Training-free? | Benchmarks | Swappable representation (for ablation)? |
|---|---|---|---|---|---|
| **ToG / ToG-2** | github.com/GasolSun36/ToG → DataArcTech/ToG; github.com/DataArcTech/ToG-2 | NL-verbalized `(entity, relation, entity)` triples; ToG-2 adds retrieved text passages | ✅ pure prompting (GPT-3.5/4 or local LLM) | CWQ, WebQSP, GrailQA, QALD10-en, WebQuestions, ZeroShotRE, Creak; ToG-2: HotpotQA, FEVER | Partial — formatting functions in `freebase_func.py`/`wiki_func.py` are separable but interleaved with the beam-search/pruning loop |
| **RoG** | github.com/RManLuo/reasoning-on-graphs (arXiv:2310.01061) | Linearized relation-path chains: `"A -> rel -> B -> rel -> C"` | ❌ planner is a fine-tuned Llama2 (2×A100-80GB); ✅ "plug-and-play" reasoning stage accepts any frozen LLM | RoG-WebQSP, RoG-CWQ | ✅ Yes — path retrieval (`gen_rule_path.py`) and prompt templating (`predict_answer.py --prompt_path`) are separate CLI stages |
| **G-Retriever** | github.com/XiaoxinHe/G-Retriever (arXiv:2402.07630, NeurIPS'24) | Dual: CSV-text subgraph description **+** GNN-encoded soft-prompt tokens | ❌ GNN/projector always trained (frozen-LLM mode); optional full LoRA | ExplaGraphs, SceneGraphs, WebQSP | ✅ Cleanest example — `retrieval_via_pcst()` returns `(graph_tensor, desc_text)`; text branch swappable independent of GNN branch |
| **GNN-RAG** | github.com/cmavro/GNN-RAG | Verbalized shortest reasoning paths from GNN-retrieved answer nodes | Mixed — GNN trained (or pretrained outputs reused); LLM stage can be frozen/RAG-style | WebQSP, CWQ (shares RoG codebase/datasets) | Likely yes (RoG-style separation; not independently verified at file level) |
| **StructGPT** | github.com/RUCAIBox/StructGPT (arXiv:2305.09645) | Iteratively retrieved linearized relations/triples via per-data-type "interfaces" | ✅ ChatGPT API, no fine-tuning | WebQSP, MetaQA (1/2/3-hop); also Spider/TabFact/WTQ (non-KG) | Partial — modular per data-type file, internal loop not fully factored |
| **KG-GPT** | github.com/jiho283/KG-GPT (arXiv:2310.11220, EMNLP'23 Findings) | Retrieved triples linearized as text for Segmentation→Retrieval→Inference | ✅ GPT-3.5-turbo API | FactKG, MetaQA (1/2/3-hop) | Partial — per-dataset scripts, not one reusable function |
| **KAPING** | 🛑 **No official repo** (only unofficial `github.com/jasmine95dn/kaping_prompt_zero-shot`) | Verbalized retrieved triples prepended to prompt (per arXiv:2306.04136) | ✅ explicitly "completely zero-shot" | Unverified from abstract alone | Cannot assess — no code |
| **KoPA** | github.com/zjukg/KoPA (arXiv:2310.06671, AAAI) | **Soft prompt**: frozen KGE (e.g. RotatE) → linear adapter → virtual prefix tokens concatenated with LLaMA token embeddings | ❌ adapter + LoRA jointly fine-tuned | CoDeX-S, FB15K-237N, UMLS (KG **completion**, not KGQA) | ✅ Structurally clean — `PretrainKGEmbedding.forward()` is a self-contained module, separate from `Prompter.generate_prompt()` |
| **GraphToken** | 🛑 **No official repo found** (Google Research, arXiv:2402.05862) | Learned soft "graph token" encoding prepended to frozen LLM | ❌ graph-encoder trained, LLM frozen | Unconfirmed (appears to be graph-reasoning, not standard KGQA) | Cannot assess — no code |
| **Microsoft GraphRAG** | github.com/microsoft/graphrag (maintenance mode; arXiv:2404.16130) | LLM-extracted entity graph → hierarchical community summaries → text paragraphs in prompt | ✅ pure prompting pipeline (indexing + query) | No standard KGQA benchmark — narrative/private-document QA focus | ✅ By pipeline design — indexing vs. query stages separable, prompts configurable |
| **LightRAG** | github.com/HKUDS/LightRAG | Dual-level (entity + theme) graph retrieval → text context combined with chunks | ✅ prompting-only, pluggable LLM backend | Not confirmed from README (domain QA/RAGAS-based) | Likely yes — modular indexing/retrieval, not verified at function level |
| **SubgraphRAG** | github.com/Graph-COM/SubgraphRAG (arXiv:2410.20724, ICLR'25) | Scored/ranked triples → "triplets" text in system prompt | ✅ LLM stage training-free (separate small MLP retriever is trained) | WebQSP, CWQ | ✅ Very clearly — `retrieve/` vs `reason/prompts.py` cleanly separated, directly comparable to G-Retriever |
| **KG-Agent** | 🛑 **No official repo found** (arXiv:2402.11163) | Agent-toolbox KG operations; serialization unconfirmed | Likely requires some tuning (unconfirmed) | WebQSP, CWQ, GrailQA, KQA Pro, MetaQA, WQ/NQ/TQ (confirmed via paper appendix) | Cannot assess — no code |
| **ChatKBQA** | github.com/LHRLAB/ChatKBQA (ACL'24 Findings) | **Not verbalized-subgraph-in-prompt** — fine-tuned LLM generates a logical form (S-expression), then grounds it via Freebase Virtuoso SPARQL | ❌ fine-tunes LLM for S-expression generation | WebQSP, CWQ | Not applicable — qualitatively different (Generate-then-Retrieve semantic parsing, not Retrieve-then-Verbalize-then-Read) |
| **GRAG** | github.com/HuieL/GRAG (arXiv:2405.16506) | Dual text-view (flattened node/edge text, G-Retriever-style) + graph-view (structural encoding) | ❌ (frozen-LLM option, built on G-Retriever codebase) | ExplaGraphs | Likely yes — inherits G-Retriever-style separation (not independently re-verified) |

**Gaps:** No public code could be found for **KAPING, GraphToken, KG-Agent** despite extensive GitHub/arXiv searching — these can only be reproduced from paper descriptions. **ChatKBQA** and **Microsoft GraphRAG** don't fit the "retrieve→verbalize→read" pattern the other frameworks share, so the "swap only the serialization" ablation framing doesn't map cleanly onto them. **G-Retriever**, **SubgraphRAG**, **KoPA**, and **RoG** are the four frameworks with source-level-confirmed, cleanly modular subgraph→representation boundaries — these are your best candidates for a controlled format-ablation study (hold retrieved subgraph fixed, swap the serializer).

---

## Part C — Tooling stack (all verified live via GitHub/docs fetch)

| Category | Tool | URL | License | Status (Oct 2026) | Key feature for this project |
|---|---|---|---|---|---|
| Eval harness | lm-evaluation-harness | github.com/EleutherAI/lm-evaluation-harness | MIT | Active | YAML custom tasks; HF/vLLM/API backends; native LoRA/PEFT eval |
| Eval harness | OpenCompass | github.com/open-compass/opencompass | Apache-2.0 | Active | 100+ datasets; HF/LMDeploy/vLLM backends; distributed eval |
| Eval harness | HELM | github.com/stanford-crfm/helm | Apache-style | **Maintenance mode since Jun 2026** | Multi-metric (accuracy/bias/efficiency) holistic eval |
| Eval harness | lighteval | github.com/huggingface/lighteval | MIT | Active | `vllm`/`sglang`/`accelerate`/custom backends; untested on Windows |
| Inference | vLLM | github.com/vllm-project/vllm | Apache-2.0 | Active | PagedAttention; GPTQ/AWQ/GGUF/FP8/INT4; multi-LoRA; **no confirmed native soft-prompt/embedding injection** — would need custom `prompt_embeds` wrapper for GraphToken/KoPA |
| Inference | Ollama | github.com/ollama/ollama | MIT | Active | GGUF, one-line local serving, REST API |
| Inference | llama.cpp | github.com/ggml-org/llama.cpp | MIT | Active | GGUF, 1.5–8-bit quant, CPU+GPU hybrid offload |
| Inference | SGLang | github.com/sgl-project/sglang | Apache-2.0 | Active | RadixAttention (prefix/KV-cache reuse) — useful for shared system-prompt reuse across format conditions |
| Inference | TGI | github.com/huggingface/text-generation-inference | Apache-2.0 | **Maintenance mode** — HF recommends vLLM/SGLang instead | Continuous batching, guidance/JSON constrained output |
| KG library | PyKEEN | github.com/pykeen/pykeen | MIT | Active | TransE/ComplEx/RotatE/DistMult (40 models), 37 datasets — KG-embedding baseline arm |
| KG library | DGL-KE | github.com/awslabs/dgl-ke | Apache-2.0 | Low activity (superseded by AWS GraphStorm) | Scalable TransE/RotatE/etc. training; optional/secondary |
| KG library | rdflib | github.com/RDFLib/rdflib | BSD-3 | Active | RDF/XML, Turtle, N3, JSON-LD, SPARQL 1.1 — generates multiple serialization variants |
| KG library | NetworkX | github.com/networkx/networkx | BSD-3 | Active | Subgraph extraction, graph algorithms |
| KG library | PyG | github.com/pyg-team/pytorch_geometric | MIT | Active | GCN/GAT layers for GNN-RAG-style encoders |
| KG library | Neo4j Community | github.com/neo4j/neo4j | **GPLv3** (Enterprise features excluded) | Active | Cypher, ACID graph storage for larger KGs |
| Structured output | outlines | github.com/dottxt-ai/outlines | Apache-2.0 | Active | JSON-schema/regex constrained decoding — normalizes answer format across serialization conditions for fair scoring |
| Structured output | guidance | github.com/guidance-ai/guidance | MIT | Active | Regex/CFG-constrained `gen()`/`select()`; multi-backend |
| Tracking | W&B | wandb.ai → now under CoreWeave "Forge" branding | Free tier (proprietary SaaS) | Active, rebranded | Free tier capped (5 seats); separate academic-research free application exists — re-verify terms before relying on it |
| Tracking | MLflow | github.com/mlflow/mlflow | Apache-2.0 | Active, 60M+ monthly downloads | Fully self-hosted, no seat/storage caps — **recommended default** over W&B for guaranteed free use |

**Notable caveats:** HELM and TGI are both now in maintenance mode (still usable, not actively developed) — prefer OpenCompass/lighteval/lm-eval-harness + vLLM/SGLang as primary. vLLM's support for literal soft-prompt/embedding-vector injection (needed to reproduce GraphToken/KoPA) is **not confirmed** from its README; verify via `docs.vllm.ai`'s `prompt_embeds` feature or fall back to a custom HF `transformers` + PEFT pipeline. Neo4j Community's GPLv3 is more restrictive than every other MIT/Apache/BSD tool here — flag in any licensing section.

---

## Part D — Experimental design for a fair cross-format comparison

### D.1 Core principle
Isolate **one independent variable** — the serialization format of a KG subgraph presented to the LLM — by holding every other pipeline stage fixed. This directly targets the paper's stated problem: published KG-LLM comparisons routinely differ in retrieval, backbone, and prompt construction simultaneously, so performance deltas cannot be attributed to the representation alone.

### D.2 Protocol

1. **Freeze the retrieval stage.** Pick one retriever (e.g., SubgraphRAG's trained MLP scorer, or G-Retriever's PCST, or a fixed k-hop NetworkX extraction) and **cache the exact retrieved subgraph** (node/edge IDs) per question *once*, before any formatting. Every format condition consumes the identical cached subgraph — this directly neutralizes the "different retrieved subgraphs" confound.
2. **Vary only the serializer.** Implement a single `subgraph -> prompt_string` interface with interchangeable backends, e.g.:
   - Raw triples: `(h, r, t)` tuples as text
   - Natural-language verbalization: "h's r is t."
   - Structured formats: JSON, Cypher-like, Markdown table, CSV (as in G-Retriever)
   - Linearized paths (RoG-style arrow chains)
   - KG-embedding / soft-prompt injection (KoPA-style, white-box only — requires local model)
   Use the KoPA/G-Retriever/SubgraphRAG codebases as templates since their retrieval/serialization boundary is already modular (see Part B).
3. **Control token budget.** Truncate/pad every format to the same token count (measured with the backbone's own tokenizer) so no format gets an "information volume" advantage purely from being more token-efficient — report both *accuracy at equal token budget* and *accuracy at equal information content* (same triple set) as two separate axes.
4. **Shuffle order.** Randomize triple/node order within the subgraph across multiple runs per question to measure order sensitivity (LLMs are known to be position-sensitive to list order) — report mean ± std across shuffles, not a single run.
5. **ID vs. label.** Run each format twice: once with human-readable entity/relation labels, once with opaque IDs (e.g., Freebase MIDs) — this separates "the model is using world knowledge/memorized labels" from "the model is actually reasoning over the provided structure," and is a core contamination/shortcut check.
6. **Multiple seeds / prompt paraphrases.** For each format, generate ≥3–5 semantically-equivalent prompt paraphrases (differing instruction wording, few-shot example choice, separators) and run each at temperature 0 (deterministic) plus a few sampling seeds if using stochastic decoding — report variance, not a single point estimate. This operationalizes the Sclar et al. and He et al. formatting-sensitivity findings (below) as part of the measurement itself rather than ignoring them.
7. **Backbone fixed, swept.** Run the full format × paraphrase × shuffle grid on at least 2–3 backbone LLMs from Part A (e.g., one Llama, one Qwen, plus OLMo 2 for the contamination check) to test whether format effects are backbone-dependent or general.
8. **No-context / contamination baselines.** Include:
   - A **no-context baseline**: question only, no retrieved subgraph at all — if a model answers correctly without any KG context, that question is likely contaminated/memorized and should be flagged or excluded from format comparisons.
   - For OLMo 2 specifically, cross-check whether benchmark question/answer text appears in the published Dolma pretraining corpus (n-gram/exact-match overlap) — not possible for closed-data models (Llama/Qwen/Gemma/Mistral/Phi), which is precisely OLMo 2's value here.
   - A **shuffled/corrupted-KG baseline**: feed a subgraph with randomly wrong triples — if performance doesn't drop, the model isn't actually using the graph content.
9. **Answer matching / scoring.** Standardize evaluation protocol *before* comparing formats: use Hits@1 **and** token-level F1 **and** exact-match, computed identically across all format conditions; use constrained decoding (outlines/guidance) to force a consistent answer envelope (e.g., a fixed JSON schema `{"answer": "..."}`) so that formatting differences in the *input* don't leak into scoring differences caused by *output* format variance — this neutralizes the "different answer matching" confound directly.
10. **Statistical testing.** Because the same question set is evaluated under every format condition (paired design), use **McNemar's test** for pairwise binary-correctness comparisons between two formats on the same model, and **bootstrap resampling** (over questions) to get confidence intervals on aggregate metrics (Hits@1, F1) per format; apply multiple-comparison correction (Bonferroni/Holm) when comparing >2 formats pairwise. Report effect sizes, not just p-values.

### D.3 Known confounders in published KG-LLM comparisons (and how the protocol above addresses each)

- **Different retrieved subgraphs across methods** — papers compare end-to-end pipelines (retrieval + serialization + reasoning combined), so a method with a better retriever looks better even if its serialization is worse. *Mitigation: freeze retrieval (D.2 step 1).*
- **Different backbone LLMs** — ToG uses GPT-4, RoG fine-tunes Llama2, SubgraphRAG/G-Retriever use varying LLMs; reported numbers are not comparable across papers because the backbone itself varies. *Mitigation: sweep a fixed small set of backbones (D.2 step 7).*
- **Prompt/format sensitivity as an unaddressed nuisance variable**:
  - Sclar, Choi, Tsvetkov, Suhr (2023), *"Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design (or: How I Learned to Start Worrying About Prompt Formatting)"* — [arXiv:2310.11324](https://arxiv.org/abs/2310.11324) — shows LLM accuracy varies by up to tens of points under purely spurious formatting changes (separators, casing, spacing) with no semantic content change, and that this sensitivity doesn't shrink reliably with model scale. Directly motivates D.2 step 6 (multiple paraphrases, report variance).
  - He et al. (2024), *"Does Prompt Formatting Have Any Impact on LLM Performance?"* — [arXiv:2411.10541](https://arxiv.org/abs/2411.10541) — shows format choice (plain text vs. Markdown vs. JSON vs. YAML, etc.) causes significant, inconsistent performance swings across models/tasks, reinforcing that a "format effect" measured on one model/one paraphrase can't be generalized. Directly motivates testing multiple serializations **and** multiple backbones (D.2 steps 2, 7).
- **Different answer-matching/scoring protocols** — some papers use strict exact-match, others use substring/F1, others use Hits@1 over a ranked candidate list; a method can look better purely because of a looser scorer. *Mitigation: standardize scoring and force structured output (D.2 step 9).*
- **Token-budget confound** — more verbose formats (e.g., full NL sentences) may simply contain more inferential redundancy than terse ones (bare triples) at equal information content, conflating "format quality" with "context length." *Mitigation: D.2 step 3 (equal-token and equal-information conditions reported separately).*
- **Contamination / memorization** — a backbone may answer correctly from pretraining memory regardless of the provided (possibly irrelevant or even wrong) KG context, making representation comparisons meaningless on already-memorized questions. *Mitigation: no-context and corrupted-KG baselines (D.2 step 8); OLMo 2's open Dolma corpus enables a hard contamination check unavailable for closed-data models.*
- **ID vs. natural-language label leakage** — verbalized-label triples may let the model exploit surface-form lexical overlap with the question rather than graph structure; opaque-ID formats remove this shortcut. *Mitigation: D.2 step 5.*
- **Order/position sensitivity** — LLMs are known to weight earlier/later list positions differently (e.g., "lost in the middle" effects), so triple/path ordering in the prompt can itself be a hidden confound distinct from format. *Mitigation: D.2 step 4.*
- **Training-required vs. training-free methods compared head-to-head** — e.g., KoPA/G-Retriever/GraphToken require trained adapters while ToG/StructGPT/KAPING are zero-shot; a representation that "wins" may really be winning because of extra trainable parameters, not because the format itself is superior. *Mitigation: explicitly stratify comparisons by training-free vs. trained-adapter conditions rather than pooling them (see Part B table's "Training-free?" column), and report parameter/compute budget per condition.*

---

## Overall gaps / follow-ups for the student to verify close to experiment time
1. Re-check Groq/Gemini/Mistral numeric rate limits live in each account dashboard — these providers deliberately keep only account-specific figures, not static published tables, and GitHub Models disappeared entirely since earlier surveys (retired July 30, 2026).
2. Confirm whether vLLM's `prompt_embeds` feature (or a custom `transformers`+PEFT wrapper) is required for reproducing GraphToken/KoPA-style embedding injection — not confirmed from vLLM's README alone.
3. KAPING, GraphToken, and KG-Agent have **no official code** — plan to reimplement from paper descriptions (only an unofficial KAPING repo exists) if these three are needed for the ablation; prioritize RoG, G-Retriever, SubgraphRAG, and KoPA instead, since their retrieval/serialization split is source-verified as modular.
4. LightRAG's and GraphToken's exact benchmark sets were not fully confirmed from README/abstract excerpts alone — fetch full papers' experiment sections if these are included in the final comparison.
5. OLMo 2's 4,096-token context ceiling may be too short for longer linearized-subgraph prompts — pre-check token counts before including it in multi-hop conditions.
