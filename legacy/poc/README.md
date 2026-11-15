# PoC: KG representation vs LLM accuracy

Small proof of concept for the research question: *does the format in which a knowledge
graph is put into the prompt change how well an LLM answers questions?*

- **Benchmarks (3):** MetaQA 2-hop (movies KB), WebQSP and CWQ (Freebase, RoG versions with
  pre-extracted subgraphs). Test split, random sample of `--n` questions each (seed 0).
- **Model (1):** `Qwen/Qwen2.5-1.5B-Instruct` (fits a 6 GB GPU, greedy decoding).
- **Formats (4) + baseline:** `edge_list`, `natural_language`, `json`, `turtle`, and `no_kg`
  (closed-book: no facts given).
- **Metrics:** Hits@1 (is the first answer correct?) and F1 over the answer list, plus average
  prompt length in tokens.

## How it works

1. `data.py` downloads the data from Hugging Face and builds **one fixed subgraph per question**:
   triples on the shortest path(s) from the question entity to the answers (evidence) + random
   neighbouring triples (distractors), max 40, shuffled with a fixed seed. MetaQA subgraphs are
   often smaller because many entities simply have few neighbours.
2. `formats.py` prints that same list of triples in each format (a few lines of code per format).
3. `run.py` asks the model every question once per format and scores the answers.

Because the subgraph always contains the answer, this measures **how well the model reads each
format**, not how good retrieval is.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip install -r poc\requirements.txt
cd poc
..\.venv\Scripts\python run.py --n 100          # ~20 min on an RTX 3060 laptop GPU
..\.venv\Scripts\python run.py --n 20 --model Qwen/Qwen2.5-0.5B-Instruct   # quicker / smaller
```

Outputs in `results/`: `report.html` (tables), `summary.csv`, `predictions.jsonl` (every
prompt's answer and score), `examples.txt` (what each format looks like).

## Results (n = 100 per benchmark, Qwen2.5-1.5B-Instruct)

| Format | MetaQA-2hop | WebQSP | CWQ | Avg tokens (WebQSP) |
|---|---|---|---|---|
| `no_kg` (baseline) | 0.07 | 0.24 | 0.14 | 61 |
| `edge_list` | 0.73 | 0.80 | **0.71** | 687 |
| `natural_language` | 0.73 | **0.84** | 0.65 | 560 |
| `json` | **0.80** | 0.76 | 0.67 | 745 |
| `turtle` | **0.80** | 0.73 | 0.65 | 751 |

Hits@1; best per benchmark in bold. Takeaways: giving the facts helps enormously (+50–70 pts);
**the best format differs per benchmark** (swing of 6–11 pts), which matches the literature
(no universal winner). Natural language is ~25% cheaper in tokens. With n = 100 these gaps are
suggestive, not yet statistically solid; the full study needs more questions, models and seeds.

## Limitations (it's a PoC)

- 100 questions per benchmark and one small model: differences of a few points can be noise.
- Oracle subgraph (answer always present) and simple string-match scoring (aliases not handled).
- The natural-language format is a naive template (`subject relation object.`).
- JSON and Turtle group triples by subject, so they also change the order of facts.
