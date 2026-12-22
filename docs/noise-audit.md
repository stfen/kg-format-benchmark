# Noise audit

How much noise the phase-3 setup adds to each question's context, and how noisy the benchmarks' own contexts are.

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
| BioStrat-QA | natural_language | 574.9 | 138.5 | 436.4 | 75.8% | 11.5 |
| BioStrat-QA | json | 983.9 | 164.1 | 819.8 | 83.1% | 21.6 |
| BioStrat-QA | turtle | 884.2 | 166.7 | 717.5 | 80.9% | 18.9 |
| HiddenPathQA | edge_list | 682.8 | 155.5 | 527.3 | 77.2% | 14.5 |
| HiddenPathQA | natural_language | 518.2 | 133.5 | 384.7 | 74.1% | 10.6 |
| HiddenPathQA | json | 822.9 | 176.7 | 646.3 | 78.5% | 17.8 |
| HiddenPathQA | turtle | 783.9 | 177.7 | 606.2 | 77.3% | 16.7 |
| ChronoQG | edge_list | 1203.4 | 446.4 | 757.0 | 62.7% | 27.4 |
| ChronoQG | natural_language | 998.2 | 377.7 | 620.5 | 61.9% | 22.5 |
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
