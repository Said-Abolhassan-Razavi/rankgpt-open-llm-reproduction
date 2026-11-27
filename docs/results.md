# All results

nDCG values are × 100. “Paper” numbers are from Sun et al. 2023 (arXiv v3). Our numbers come from logged runs:

- RankZephyr: [`rankzephyr-testbed/REPORT.md`](../rankzephyr-testbed/REPORT.md) and
  [`rankzephyr-testbed/rankgpt-repro/results/`](../rankzephyr-testbed/rankgpt-repro/results/)
- Qwen: [`qwen-zero-shot/NOTES.md`](../qwen-zero-shot/NOTES.md) and [`qwen-zero-shot/results/`](../qwen-zero-shot/results/)

## 1. NovelEval: the paper’s own test

Same 21 questions and 20 passages each as in the paper; passages randomly shuffled before re-ranking, as the paper
describes. One window of 20 per query.

| System | Input order | nDCG@1 | nDCG@5 | nDCG@10 |
|---|---|:-:|:-:|:-:|
| BM25 (paper) | not applicable | 33.33 | 45.96 | 55.77 |
| BM25 (ours, one index per question) | not applicable | 30.95 | 43.92 | 55.36 |
| monoT5-3B (paper) | not applicable | 83.33 | 78.38 | 84.62 |
| Cross-encoder MiniLM-L6 (testbed’s `ce`, ours) | not applicable | 73.81 | 72.94 | 77.08 |
| gpt-3.5-turbo (paper) | shuffled | 76.19 | 74.15 | 75.71 |
| **Qwen2.5-7B, paper’s prompt (ours)** | shuffled, 5 seeds | 81.43 ± 1.99 | 76.92 ± 2.61 | **79.67 ± 2.80** |
| **RankZephyr-7B 4-bit (ours)** | shuffled, 3 seeds | 87.30 ± 2.97 | 87.09 ± 1.74 | **89.17 ± 0.78** |
| RankZephyr-7B 4-bit (ours) | BM25 | 83.33 | 85.22 | 88.89 |
| RankZephyr-7B 4-bit (ours) | released | 92.86 | 88.25 | 89.46 |
| RankZephyr-7B full precision (RankZephyr paper) | released | 92.86 | 86.15 | 89.34 |
| gpt-4 (paper) | shuffled | 85.71 | 87.49 | 90.45 |

± is the standard deviation over shuffle seeds. The paper’s numbers look like single runs with an unknown shuffle,
so differences of a few points are within noise on 21 questions.

### Qwen2.5-7B, seed by seed

| Seed | nDCG@10 before (shuffled) | nDCG@10 after | Complete rankings (of 21) | With a repeated id | With a missing id | Stopped early |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | 40.41 | 77.63 | 4 | 13 | 17 | 5 |
| 1 | 43.78 | 83.18 | 6 | 7 | 15 | 9 |
| 2 | 42.97 | 82.04 | 9 | 6 | 12 | 6 |
| 3 | 40.84 | 78.77 | 9 | 6 | 12 | 7 |
| 4 | 39.86 | 76.76 | 4 | 10 | 17 | 7 |
| **All** | **41.57 ± 1.71** | **79.67 ± 2.80** | **32 of 105** | 42 | 73 | 34 |

- 99 of the 105 query–seed pairs improved; averaged over seeds, the gain is +38.1 points (paired t = 10.9,
  sign-flip permutation p < 0.00001).
- No answer used an out-of-range id or hit the 300-token cap. The parser silently repairs the other errors, so
  the score hides them.
- Timing (laptop, plugged in): 2.6 s reading the prompt, 2.1 s generating, 7.0 s per call in total.

### RankZephyr output quality on NovelEval

104 of 105 windows were well-formed, and 2 ids were missing in total.

## 2. The class testbed (main result)

RankZephyr re-ranks the testbed’s BM25 top 50 (ArguAna: top 20); scored by the testbed’s shared script on all test
queries, against the spring cross-encoder `ce`.

| Dataset | Queries | BM25 | `ce` | RankZephyr | Δ vs. `ce` [95% CI] | p |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| SciFact | 300 | 67.6 | 68.8 | **74.0** | +5.2 [+2.3, +8.1] | 0.0006 |
| NFCorpus | 323 | 32.1 | 34.7 | **36.1** | +1.4 [+0.2, +2.6] | 0.026 |
| ArguAna | 1,406 | 51.6 | 42.2 | **50.4** | +8.2 [+6.2, +10.0] | < 0.001 |

Against BM25 (paired test on the same per-query scores): SciFact +6.4 (p = 2·10⁻⁵), NFCorpus +4.0 (p = 6·10⁻¹⁰),
ArguAna about −1, not significant.

> **Open check:** the testbed’s table gives ArguAna BM25 = 51.6; the RankZephyr report’s own paired test used 51.43.
> The difference does not change any conclusion, but it is not yet explained.

## 3. Gains over BM25, compared with the paper

Our BM25 and the paper’s are different programs, so we compare the gain each re-ranker adds over its own BM25.

| Dataset | Ours: BM25 → RankZephyr | Our gain | Paper: gpt-3.5 gain | Paper: gpt-4 gain |
|---|:-:|:-:|:-:|:-:|
| SciFact | 67.6 → 74.0 | +6.4 | +2.5 | +7.1 |
| NFCorpus | 32.1 → 36.1 | +4.0 | +4.9 | +7.7 |
| ArguAna | 51.6 → 50.4 | about −1 | not in the paper | not in the paper |

## 4. What RankZephyr actually did

| Dataset | Valid rankings | Windows missing an id | Words kept per passage (median) | Passages cut | Share of each passage read |
|---|:-:|:-:|:-:|:-:|:-:|
| SciFact | 99.9% | 1.7% | 102 | 97.0% | 57% |
| NFCorpus | 100% | 1.0% | 112 | 94.9% | 60% |
| ArguAna | 99.6% | 0.7% | 133 | 67.4% | 78% |

## 5. Cost

| | Time |
|---|:-:|
| RankZephyr, one window (laptop, 8 GB, chunked prompt reading) | 13.5 s |
| SciFact / NFCorpus / ArguAna | 3.8 h / 4.2 h / 5 h |
| All three (3,898 windows) | about 13 h |
| Qwen2.5-7B, one window (Ollama) | 7.0 s |
| The spring cross-encoder, same candidates | minutes |

## 6. A lesson on sample size

On the first 50 NFCorpus queries, RankZephyr was 0.8 below `ce` (p = 0.68). On all 323 queries it is 1.4 above
(p = 0.026). We report full runs only.

## 7. Distillation at small scale

Student: MiniLM-L6 (22M parameters), RankNet loss, the paper’s released ChatGPT rankings of 10K MS MARCO queries,
2 epochs, BM25 top 50.

| Model | SciFact | NFCorpus | ArguAna | NovelEval |
|---|:-:|:-:|:-:|:-:|
| `ce` (MiniLM-L6 trained on all of MS MARCO) | 68.8 | 34.7 | 42.2 | 77.1 |
| Student on ChatGPT’s rankings | 64.5 | 33.6 | 27.9 | 72.5 |
| Student on MS MARCO labels, same queries | 21.6 | 22.4 | 2.5 | 42.1 |

Same direction as the paper (BEIR avg: 53.03 from ChatGPT’s rankings, 42.64 from labels), but our much smaller
student stays below `ce` (SciFact −4.3, p = 0.002; NFCorpus −1.1, p = 0.024).

## 8. Ways to ask a small model (Flan-T5-large, 780M)

SciFact, first 100 test queries, BM25 top 50 (BM25 = 71.65, `ce` = 71.41 on these queries). Reference: Setwise
paper (Zhuang et al., SIGIR 2024), all queries, top 100 (BM25 = 67.9).

| Method | Ours | Setwise paper | Calls per query | Seconds per query |
|---|:-:|:-:|:-:|:-:|
| Relevance generation (yes / no) | 51.50 | 50.4 | 2 | 1.8 |
| Query generation | 70.17 | 64.4 | 2 | 1.7 |
| Permutation generation (windows of 4) | 68.32 | 65.0 | 120 | 32.0 |
| Listwise, likelihood | 66.79 | 63.9 | 120 | 15.4 |
| Setwise, heapsort | 63.21 | 62.0 | 46 | 8.7 |
| Setwise, bubblesort | 70.22 | 63.6 | 151 | 32.6 |
| Pairwise, heapsort | 74.71 | 67.1 | 132 | 27.2 |
| Pairwise, bubblesort | 75.90 | 70.0 | 339 | 66.9 |

Relevance generation is the worst, as in the RankGPT paper. At this size the listwise method does not beat BM25.

## 9. Closed-book check (Qwen)

To see whether Qwen already knows the NovelEval answers, we asked it the 21 questions with no passages. The answers
are in [`qwen-zero-shot/NOTES.md`](../qwen-zero-shot/NOTES.md), next to the paper’s reference answers, to be marked
by hand. Three answers contain the reference answer word for word (Wembley Stadium, Stade de France, Hiroshima),
so NovelEval cannot be assumed to be fully “novel” for a model released after 2023.
