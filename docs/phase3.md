# Phase 3: experiment plan

What runs, what it costs and how the nights are filled. Decisions (D…) and measurements (T05b) are in
[`.github/backlog/phase3.md`](../.github/backlog/phase3.md); how night runs work is in the
[README](../README.md#night-runs).

## Experiments

Every config in [`configs/phase3/`](../configs/phase3/) uses the same 300 questions (100 per benchmark), the order
`grouped_by_subject` (D18) and the same decoding settings: backend `hf` (D21), greedy, 48 answer tokens, at most 4096
thinking tokens, loop guard at 3 copies (D22). Only then can `kgfb analyze` pool them.

| Order | Config | Question | Models | Seeds | Noise / ablation | Conditions |
| --- | --- | --- | --- | --- | --- | --- |
| T11 | `pilot.yaml` | does everything run on the stations? | 5, thinking off and on | 0 | main grid, 10 questions per benchmark | all 6 |
| P1 | `main.yaml` | how large is the format effect? | 5 | 0, 1, 2 | main grid (`fill_to_40`) | all 6 |
| P3 | `noise.yaml` | does noise hit formats differently? | 5 | 0, 1, 2 | `r0` `r0.5` `r1` `r2` `r4` `r8` | 5 formats |
| P4 | `ablation.yaml` | what happens without part of the evidence? | 5 | 0, 1, 2 | 4 ablations | 5 formats |
| P2 | `main_thinking.yaml` | does thinking change the format effect? | 5, thinking | 0 | main grid | all 6 |
| P4 | `ablation_thinking.yaml` | the same as P4, with thinking | Qwen3.5-4B, Gemma 4 E4B, thinking | 0 | `drop_answer_hop`, `drop_all_evidence` | `edge_list`, `natural_language`, `json` |
| P5 | `main_thinking_seeds.yaml` | is P2 stable over subgraphs? | 5, thinking | 1, 2 | main grid | 5 formats |

- **`no_kg` is only in the main grid.** It shows no facts, so its prompt is the same under every seed, noise level and
  ablation. With thinking, its paired test therefore exists for seed 0 only.
- **P3 and P4 use all three seeds at once.** The backlog planned seed 0 first, but without thinking all of P3 and P4
  takes about 14 GPU hours.
- **The thinking ablation is cut down.** For the same two models, all four ablations and five formats would take about
  88 GPU hours for one seed, more than P2. The kept part answers the main question of D6 (own knowledge or copied from
  the context).

## Cost

GPU hours on an RTX 4070 Ti: generated units × mean seconds per unit from T05b (200 replies per model without
thinking, **30 with thinking, so those hours are rough**; T11 replaces them). Units are distinct prompts per model:
a prompt a model already answered in the same run is copied, not generated again.

| Config | Units per model | Qwen 0.8B | Qwen 2B | Qwen 4B | Gemma E2B | Gemma E4B | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| seconds per unit, no thinking | | 0.17 | 0.28 | 0.38 | 0.16 | 0.25 | |
| `main` | 4800 | 0.2 | 0.4 | 0.5 | 0.2 | 0.3 | **1.7** |
| `noise` | 25608 | 1.2 | 2.0 | 2.7 | 1.1 | 1.8 | **8.8** |
| `ablation` | 13685 | 0.6 | 1.1 | 1.4 | 0.6 | 1.0 | **4.7** |
| seconds per unit, thinking | | 19.8 | 36.0 | 52.8 | 11.4 | 16.6 | |
| `main_thinking` | 1800 | 9.9 | 18.0 | 26.4 | 5.7 | 8.3 | **68** |
| `ablation_thinking` | 1689 | | | 24.8 | | 7.8 | **33** |
| `main_thinking_seeds` | 3000 | 16.5 | 30.0 | 44.0 | 9.5 | 13.8 | **114** |
| `pilot`, thinking part | 180 | 1.0 | 1.8 | 2.6 | 0.6 | 0.8 | **7** |

About **230 GPU hours** after the pilot, 215 of them with thinking. Not included: loading models, the canary, and the
first download of each model on a station (Gemma E4B, 16 GB, took about 15 minutes). The longest prompts (`r8` JSON of
ChronoQG, 11.9k tokens) take seconds more than the mean, but noise prompts are shorter than the main grid's on average.

## Schedule for six stations

A night is 20:00–07:30. No station gets more than 10 of its 11.5 hours, because the estimates are rough. Whatever does
not finish resumes with the same command the next night. Each line is one station; `R=/path/on/the/shared/disk/runs`.

**Night 1: pilot, two stations.** Both start with half of Qwen 0.8B, so its canary replies are compared across them.

```bash
SHARD=1/2 scripts/night.sh $R/pilot configs/phase3/pilot.yaml qwen0.8b && scripts/night.sh $R/pilot configs/phase3/pilot.yaml qwen4b-think qwen0.8b-think
SHARD=2/2 scripts/night.sh $R/pilot configs/phase3/pilot.yaml qwen0.8b && scripts/night.sh $R/pilot configs/phase3/pilot.yaml qwen2b qwen4b gemma2b gemma4b qwen2b-think gemma2b-think gemma4b-think
```

Then the pilot report and the go for P1 (T11), before anything below.

**Night 2: P1, P3 and P4 without thinking; P2 begins.**

```bash
scripts/night.sh $R/main configs/phase3/main.yaml qwen0.8b qwen2b qwen4b gemma2b gemma4b            # 1.7 h
scripts/night.sh $R/noise configs/phase3/noise.yaml qwen4b qwen2b                                   # 4.7 h
scripts/night.sh $R/noise configs/phase3/noise.yaml qwen0.8b gemma2b gemma4b                        # 4.1 h
scripts/night.sh $R/ablation configs/phase3/ablation.yaml qwen0.8b qwen2b qwen4b gemma2b gemma4b    # 4.7 h
SHARD=1/3 scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen4b-think          # 8.8 h
SHARD=2/3 scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen4b-think          # 8.8 h
```

**Night 3: the rest of P2.**

```bash
SHARD=3/3 scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen4b-think          # 8.8 h
SHARD=1/2 scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen2b-think          # 9.0 h
SHARD=2/2 scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen2b-think          # 9.0 h
scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml qwen0.8b-think                  # 9.9 h
scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml gemma4b-think                   # 8.3 h
scripts/night.sh $R/main_thinking configs/phase3/main_thinking.yaml gemma2b-think                   # 5.7 h
```

**Night 4: P4 with thinking; P5 begins.**

```bash
SHARD=1/3 scripts/night.sh $R/ablation_thinking configs/phase3/ablation_thinking.yaml qwen4b-think          # 8.3 h
SHARD=2/3 scripts/night.sh $R/ablation_thinking configs/phase3/ablation_thinking.yaml qwen4b-think          # 8.3 h
SHARD=3/3 scripts/night.sh $R/ablation_thinking configs/phase3/ablation_thinking.yaml qwen4b-think          # 8.3 h
scripts/night.sh $R/ablation_thinking configs/phase3/ablation_thinking.yaml gemma4b-think                   # 7.8 h
SHARD=1/2 scripts/night.sh $R/main_thinking_seeds configs/phase3/main_thinking_seeds.yaml qwen0.8b-think    # 8.3 h
SHARD=2/2 scripts/night.sh $R/main_thinking_seeds configs/phase3/main_thinking_seeds.yaml qwen0.8b-think    # 8.3 h
```

**Nights 5 and 6: the rest of P5**, all with `$R/main_thinking_seeds configs/phase3/main_thinking_seeds.yaml`:

| Night | Stations | Model | Shards | Hours each |
| --- | --- | --- | --- | --- |
| 5 | 5 | `qwen4b-think` | `1/5` … `5/5` | 8.8 |
| 5 | 1 | `gemma2b-think` | – | 9.5 |
| 6 | 4 | `qwen4b-think` leftovers first, then `qwen2b-think` | `1/4` … `4/4` | 7.5 |
| 6 | 2 | `gemma4b-think` | `1/2`, `2/2` | 6.9 |

That is 32 station-nights: six nights with six stations, about nine with four. A failed or occupied station only
delays its own line.

## Rules for the nights

- **Before starting:** the GPU is free (`nvidia-smi`), and nobody else is logged in to compute. Nights only.
- **Keep a model's N in `SHARD=K/N` the same** until that model is finished in that run folder. Parts of different N
  overlap, and two stations would answer the same questions.
- **Do not `git pull` or edit the shared repository while a session runs.** All stations of a run must use one commit;
  every session records it.
- **Follow the runs** with `uv run kgfb status RUN_DIR`: units done, hours left and locks. A canary
  difference between stations is in the session's log and in `sessions/*.json`.

## Analysis

```bash
uv run kgfb analyze $R/main $R/main_thinking $R/main_thinking_seeds $R/noise $R/ablation $R/ablation_thinking --out reports/phase3
```

The pilot stays out: the loop guard is frozen only after it, and its questions are repeated in P1 and P2.
