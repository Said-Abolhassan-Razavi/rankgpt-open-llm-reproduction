# RankGPT reproduction: status report for pair 13

**Paper.** Sun et al., *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents*,
EMNLP 2023 (arXiv 2304.09542).
**Pair 13.** Said Abolhassan Razavi and Zening Wang. Session: Friday 27 November 2026.
Pull request to the course testbed: Wednesday 25 November 2026, 18:00.
**Status on 18 November 2026.** Written by Zening with Claude Code (an AI coding assistant), for Said.

---

## 1. Summary

- The reproduction of our reading plan is complete. It ran on a laptop GPU (RTX 4060, 8 GB) with open models only; no
  API was used.
- **Main result.** On the course testbed, with the shared scorer and all test queries, RankGPT-style listwise
  re-ranking with RankZephyr-7B in 4-bit beats the testbed cross-encoder `ce` on all three datasets: SciFact +0.052,
  NFCorpus +0.014, ArguAna +0.082 nDCG@10, all significant.
- Against BM25 it gains 6.4 points on SciFact and 4.0 on NFCorpus, and ties on ArguAna (−1.0, not significant).
  SciFact and NFCorpus land between the paper's gpt-3.5 and gpt-4 results.
- **NovelEval (Table 3).** 89.2 nDCG@10, the paper's GPT-4 level (90.5), on questions written after the models'
  training data.
- **Distillation (Table 7) and instruction types (Table 4).** Both reproduce the paper's direction: ChatGPT's
  permutations train a usable student while the MS MARCO labels of the same queries do not, and the eight prompting
  methods rank exactly as in the Setwise paper.
- **Submission.** The course folder is ready except the slides, the report, the demo recording and the pull request.
- **Colab.** Nothing is required any more. Four optional extensions are planned in `COLAB_PLAN.md` and coded in
  `RankGPT_Colab_Runbook.ipynb`; none is scheduled.

## 2. What the paper claims and what we reproduced

RankGPT asks a chat LLM to re-rank search results without any training: the model reads a query and 20 numbered
passages and writes their order (`[2] > [3] > [1] > ...`). A window of 20 slides from the bottom of the BM25 list to
the top with a step of 10, so good passages move up across windows. The paper finds that GPT-4 beats supervised
re-rankers on BEIR and on NovelEval, a new test set the models cannot have seen, and that the permutations can be
distilled into small re-rankers.

| paper | claim | our experiment | status |
|---|---|---|---|
| Table 3, NovelEval | GPT-4 re-ranks questions it cannot have memorised (21 questions, 20 judged passages each) | RankZephyr-7B in 4-bit, shuffled input (3 seeds), BM25 order, released order | done |
| Table 1, BEIR | permutation generation with GPT-4 beats BM25 and supervised re-rankers | RankZephyr sliding windows on the testbed's BM25 candidates: SciFact and NFCorpus (in the paper), ArguAna (testbed only), all queries | done, full runs |
| Tables 1 and 7, distillation | a small model trained on ChatGPT's permutations of 10K MS MARCO queries beats the same model trained on their MS MARCO labels | MiniLM-L6 (22M parameters) trained with RankNet on the paper's released permutations, and on the labels of the same 10K queries | done |
| Table 4, instruction types | permutation generation beats relevance generation and query generation | Flan-T5-large with 8 methods of the llm-rankers library (pointwise, listwise, setwise, pairwise), 100 SciFact queries | done |
| robustness (Table 10) | the model can miss or repeat passage ids | well-formed rate and missing ids logged for every window | done |

## 3. Setup and deviations from the paper

- **LLM.** RankZephyr-7B (`castorini/rank_zephyr_7b_v1_full`) instead of gpt-3.5 and gpt-4, because we have no API
  budget. RankZephyr is Zephyr-7B fine-tuned on RankGPT's own GPT-3.5 and GPT-4 permutations, so it is a distilled
  RankGPT, and the BEIR collections may be in its training data. We therefore compare effect sizes (gain over BM25, gap
  to the cross-encoder), not absolute values.
- **Quantisation.** 4-bit NF4 (bitsandbytes) with float16 compute. It costs nothing measurable: on NovelEval with the
  released order we get 92.86 / 88.25 / 89.46 nDCG@1/5/10; the RankZephyr paper reports 92.86 / 86.15 / 89.34 in bf16.
- **Candidates.** The course testbed's BM25 (rank-bm25, k1 = 1.2, b = 0.75, title and abstract cut to 200 words). We
  re-rank the top-50 (the paper: top-100), and on ArguAna the top-20 after removing the query's own document. Recall@100
  therefore cannot change.
- **Sliding window.** 20 passages, step 10, from the bottom up, as in the paper. Ids the model leaves out are appended
  in their previous order, as in the paper's code.
- **Context.** RankZephyr has a hard 4,096-token context. Each window's passages are cut to a common word cap so that
  the prompt fits (the rank_llm procedure): about 100–130 words per passage (section 4.5).
- **Statistics.** Paired t-test and 10,000-sample percentile bootstrap 95% confidence interval over all test queries.
  Comparisons with `ce` use the testbed's shared scorer (`testbed.py score --against ce`).

## 4. Results

### 4.1 Main result: re-ranking on the course testbed

nDCG@10 (×100), all test queries. The column against `ce` comes from the shared scorer; the column against BM25 from
our own paired test on the same per-query scores.

| dataset | queries | depth | BM25 | `ce` | RankZephyr | RankZephyr − BM25 | RankZephyr − `ce` [95% CI] | paper: BM25 / gpt-3.5 / gpt-4 |
|---|---|---|---|---|---|---|---|---|
| SciFact | 300 | 50 | 67.62 | 68.81 | **73.98** | +6.36 (p = 2e-5) | **+5.2** [+2.3, +8.1] (p = 0.0006) | 67.89 / 70.43 / 74.95 |
| NFCorpus | 323 | 50 | 32.07 | 34.66 | **36.09** | +4.02 (p = 6e-10) | **+1.4** [+0.2, +2.6] (p = 0.026) | 30.75 / 35.62 / 38.47 |
| ArguAna | 1,406 | 20 | 51.43 | 42.23 | **50.40** | −1.03 (p = 0.09) | **+8.2** [+6.2, +10.0] (p = 7e-17) | not in the paper |

- **SciFact and NFCorpus** land between the paper's gpt-3.5 and gpt-4, which fits a 7B model distilled from both.
- **ArguAna** is counter-argument retrieval, where BM25 is strong because a counter-argument shares many words with
  its argument. `ce`, trained on MS MARCO questions, falls 9 points below BM25; RankZephyr recovers almost all of it
  but does not beat BM25.
- **Output quality.** Well-formed permutations in 99.9%, 100% and 99.6% of the windows; 1.7%, 1.0% and 0.7% of the
  windows left out at least one id.
- **Small subsets mislead.** On the first 50 NFCorpus queries RankZephyr was 0.8 below `ce` (p = 0.68); on all 323
  queries it is 1.4 above (p = 0.026). We report only the full runs.
- **Cost.** 3,898 windows at 13.5 s each: about 13 hours on the laptop (SciFact 3.8 h, NFCorpus 4.2 h, ArguAna 5 h).

### 4.2 NovelEval (Table 3)

| system | input order | nDCG@1 | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| BM25 (paper) | | 33.33 | 45.96 | 55.77 |
| BM25 (ours, one index per question as in the paper) | | 30.95 | 43.92 | 55.36 |
| gpt-3.5-turbo (paper) | shuffled | 76.19 | 74.15 | 75.71 |
| gpt-4 (paper) | shuffled | 85.71 | 87.49 | 90.45 |
| monoT5-3B (paper) | | 83.33 | 78.38 | 84.62 |
| cross-encoder MiniLM-L6 (ours, the testbed's `ce` model) | | 73.81 | 72.94 | 77.08 |
| RankZephyr bf16 (RankZephyr paper) | released | 92.86 | 86.15 | 89.34 |
| RankZephyr 4-bit (ours) | released | 92.86 | 88.25 | 89.46 |
| RankZephyr 4-bit (ours) | BM25 | 83.33 | 85.22 | 88.89 |
| **RankZephyr 4-bit (ours)** | **shuffled, 3 seeds, mean ± sd** | **87.30 ± 2.97** | **87.09 ± 1.74** | **89.17 ± 0.78** |

The open 7B model reaches GPT-4's level on questions no model can have memorised, far above gpt-3.5. The input order
moves nDCG@1 by a few points and nDCG@10 by less than one. Of the 105 windows, 104 were well-formed and 2 ids were
missing in total.

### 4.3 Permutation distillation (Tables 1 and 7, small scale)

Students: MiniLM-L6 (22M parameters), RankNet loss, the 10K MS MARCO queries of the paper, 2 epochs, BM25 top-50.
nDCG@10 (×100); differences against `ce` from the shared scorer.

| model | SciFact | NFCorpus | ArguAna | NovelEval |
|---|---|---|---|---|
| `ce` (MiniLM-L6 trained on all of MS MARCO; reference) | 68.8 | 34.7 | 42.2 | 77.1 |
| student trained on ChatGPT's permutations | 64.5 (−4.3, p = 0.002) | 33.6 (−1.1, p = 0.024) | 27.9 (−14.4) | 72.5 |
| student trained on the MS MARCO labels of the same queries | 21.6 | 22.4 | 2.5 | 42.1 |

The paper's Table 1 shows the same contrast with a DeBERTa-large student (435M): 74.18 / 38.48 from the permutations
against 35.35 / 33.94 from the labels (SciFact / NFCorpus). With the same model and the same 10K queries, the
permutations give a usable re-ranker while the binary labels collapse. Unlike the paper's large student, our 22M
student does not reach the fully supervised cross-encoder.

### 4.4 Instruction types (Table 4), with Flan-T5-large

SciFact, first 100 test queries, BM25 top-50; on these queries BM25 = 71.65 and `ce` = 71.41. Reference: the Setwise
paper (Zhuang et al., SIGIR 2024), Table 3, Flan-T5-large on all SciFact queries, BM25 top-100, BM25 = 67.9.

| method | ours, nDCG@10 | Setwise paper | LLM calls per query | seconds per query |
|---|---|---|---|---|
| pointwise.yes_no (≈ relevance generation) | 51.50 | 50.4 | 2 (batches of 32) | 1.8 |
| pointwise.qlm (≈ query generation) | 70.17 | 64.4 | 2 (batches of 32) | 1.7 |
| listwise.generation (≈ permutation generation, windows of 4) | 68.32 | 65.0 | 120 | 32.0 |
| listwise.likelihood | 66.79 | 63.9 | 120 | 15.4 |
| setwise.heapsort | 63.21 | 62.0 | 46 | 8.7 |
| setwise.bubblesort | 70.22 | 63.6 | 151 | 32.6 |
| pairwise.heapsort | 74.71 | 67.1 | 132 | 27.2 |
| pairwise.bubblesort | 75.90 | 70.0 | 339 | 66.9 |

Relevance generation (yes / no) is by far the worst for a small model, 20 points below BM25, as relevance generation
is in the paper's Table 4. Query generation is the cheapest and ties BM25. With 780M parameters, listwise and setwise
do not beat BM25; only pairwise beats BM25 and `ce`, by 3–4 points, at 132–339 calls per query. The eight methods rank
exactly as in the Setwise paper; our values are 3–8 points higher because the 100-query subset is easier (BM25 71.65
against 67.9 on all queries). Times were measured with two processes sharing the GPU (one process alone is about 1.6
times faster).

### 4.5 How much of each passage RankZephyr reads

| dataset | word cap per passage (median, range) | prompt passages cut | words per candidate, and words the model saw |
|---|---|---|---|
| SciFact | 102 (86–139) | 97.0% | 179, saw 102 (57%) |
| NFCorpus | 112 (91–137) | 94.9% | 184, saw 110 (60%) |
| ArguAna | 133 (54–195) | 67.4% | 159, saw 124 (78%) |

On SciFact and NFCorpus RankZephyr beats `ce` while reading about 60% of the text `ce` reads. The cost shows in the
demo's failure query, SciFact 569: the sentence that supports the claim starts at word 128 of the abstract, the
window's cap was 122 words, and the labelled abstract fell from rank 1 (BM25 and `ce`) to rank 14. How much the cut
costs on average is not known; the optional ablation E2 in `COLAB_PLAN.md` would measure it. Cutting passages is
RankZephyr's standard procedure, not an extra deviation of ours.

## 5. Engineering findings worth reporting

1. **RankZephyr's 4,096-token limit is hard.** Longer prompts produce garbage such as `[ > [ > [` (85% of the ids
   missing); prompts up to 3.7k tokens always came back complete. Hence the context fitting of section 3.
2. **8 GB of GPU memory.** Prefilling a 4k-token prompt at once peaks at 9.4 GB; Windows then silently spills into
   system memory and a window takes 180–220 s. Prefilling in chunks of 512 tokens keeps the peak at 4.9 GB and a window
   at 13.7 s.
3. **4-bit quantisation costs nothing measurable** (NovelEval, section 3).
4. **The testbed baselines are reproduced exactly.** Our `ce` gives 0.688 / 0.347 / 0.422, as in the testbed's
   `RESULTS.md`.
5. **Windows pitfalls.** llm-rankers' data loader starts worker processes that cost 45 s per query on Windows
   (`num_workers=0` is 24 times faster); transformers 5 removed `tokenizer.batch_encode_plus`. Both are patched in our
   vendored copy of llm-rankers.
6. **Everything is cached.** Each LLM window is one JSON line in `cache/listwise/`, so any run can be stopped and
   resumed, and every number can be recomputed from the cache without a GPU.

## 6. The course submission

The folder is `ir2-testbed/pairs/13-rankgpt` on the laptop; `pair13-submission/` in this package is a copy.

| required | status |
|---|---|
| `README.md`, how to run in at most 10 lines | done; please check the author line ("Pair: Zening and Said") |
| `reproduce.ipynb`, one key result | done: replays NovelEval (Table 3) from the cache without a GPU, then the distillation table and the testbed table |
| `method.py` | done: re-ranks the testbed's BM25 candidates with RankZephyr (or a distilled student); with the bundled window cache it rebuilds the three runs in about 3 minutes without a GPU |
| `results.json` | done, written by `testbed.py score --against ce` for the three datasets |
| `demo.md` | done: hero, failure and wildcard queries; **the link to the fallback recording is missing** |
| `slides.pdf` | **to do** |
| `report.pdf` | **to do** |
| pull request | **to do**, by Wednesday 25 November, 18:00. Run files (`runs/`) stay local, as the testbed asks; the window cache (1.4 MB) goes in, so that `method.py` runs without a GPU |

**Demo queries.** `python pairs/13-rankgpt/demo.py hero | fail | wild` prints BM25, `ce` and RankZephyr side by side
from the cache, without a GPU, in a few seconds.
- **Hero**, SciFact 1278: "The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune
  events." BM25 and `ce` score 28.9, RankZephyr 100. The labelled abstract contradicts the claim without using its
  words ("co-IR", "blockade"); RankZephyr moves it from rank 10 to rank 1.
- **Failure**, SciFact 569: "In adult tissue, most T cells are memory T cells." BM25 and `ce` score 100, RankZephyr 0,
  because the evidence sentence was cut from the prompt (section 4.5).
- **Wildcard backup**, NFCorpus PLAIN-977: "crib death". BM25 and `ce` score 0, RankZephyr 46.9: the model knows that
  crib death is sudden infant death syndrome.

Questions from the room run live with `--interactive` (BM25 and `ce` over the corpus, then one RankZephyr window). The
BM25 and `ce` part is tested; the live RankZephyr window is not tested yet.

## 7. Open tasks

Who does what is still open between us; please say which parts you would like to take.

| task | notes | due |
|---|---|---|
| report (`report.pdf`) | sections 2–5 of this document can be the starting point | before the pull request |
| slides (`slides.pdf`) | | before the pull request |
| demo: try one live question on the laptop GPU, record the fallback video, add the link to `demo.md` | | before the pull request |
| decide on the optional Colab runs E2 and E4 | they only feed the report; results needed by about 22 November | 22 November |
| check the author line, open the pull request | only `pairs/13-rankgpt` | Wednesday 25 November, 18:00 |
| rehearse the talk and the demo | | before 27 November |

## 8. Caveats for the discussion

- RankZephyr is not GPT-4. It was trained on RankGPT's permutations (the paper's own distillation idea), and the BEIR
  collections may be in its training data.
- We re-rank the BM25 top-50 instead of the top-100 (the optional E4 tests this), and the ArguAna top-20.
- Our distillation is much smaller than the paper's (22M MiniLM against 435M DeBERTa-large, 2 epochs).
- The Flan-T5 study uses 100 SciFact queries, not all 300.
- RankZephyr reads about 60% of each passage on SciFact and NFCorpus (section 4.5).

## 9. What is in this package

| path | what |
|---|---|
| `README.md` | start here: contents, how to open things, what is left out |
| `REPORT.md` | this report |
| `COLAB_PLAN.md` | the optional Colab experiments: what, why, cost, how to read the results |
| `RankGPT_Colab_Runbook.ipynb` | the one notebook with every Colab step, its guidance and its code |
| `rankgpt-repro/` | all research code, the data the Colab runs need, the window caches and every result file |
| `pair13-submission/` | a copy of the course submission folder |

All numbers in this report are in `rankgpt-repro/results/summary.md` and the JSON files next to it.

## 10. AI use

Claude Code, Anthropic's AI coding assistant, wrote most of the code, ran the experiments on Zening's laptop under
Zening's direction, and drafted this report, the Colab plan and the notebooks. All numbers come from the logged runs in
`rankgpt-repro/results/` and can be recomputed from the window caches. Please check anything you will present
yourself, and say if something looks wrong.
