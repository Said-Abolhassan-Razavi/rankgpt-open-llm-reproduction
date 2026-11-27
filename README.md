<div align="center">

# RankGPT with Open LLMs

**A reproduction of listwise LLM re-ranking on a laptop GPU, without any paid API**

[![checks](https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction/actions/workflows/checks.yml/badge.svg)](https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction/actions/workflows/checks.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2304.09542-b31b1b.svg)](https://arxiv.org/abs/2304.09542)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)

Reproducing **“Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents”**
([Sun et al., EMNLP 2023](https://arxiv.org/abs/2304.09542), Outstanding Paper Award)

Information Retrieval 2 seminar · Université Paris-Saclay · Pair 13 · November 2026

</div>

---

## Contents

1. [Overview](#1-overview)
2. [Key findings](#2-key-findings)
3. [Background: re-ranking in search](#3-background-re-ranking-in-search)
4. [What the paper did](#4-what-the-paper-did)
5. [Our reproduction](#5-our-reproduction)
6. [Results](#6-results)
7. [Analysis: what we learned](#7-analysis-what-we-learned)
8. [Limitations: what did not work](#8-limitations-what-did-not-work)
9. [Reproducibility](#9-reproducibility)
10. [Environment](#10-environment)
11. [Repository structure](#11-repository-structure)
12. [Documentation](#12-documentation)
13. [FAQ](#13-faq)
14. [Acknowledgements](#14-acknowledgements)
15. [License and citation](#15-license-and-citation)

---

## 1. Overview

The paper shows that a chat model such as GPT-4 can re-rank search results **with only a prompt and no training**,
and beat re-rankers trained on large labelled datasets. Its experiments rely on the paid OpenAI API. We had no API
budget, so we asked a practical question:

> **Does RankGPT’s method still work with open models that run locally on an 8 GB laptop GPU?**

We answered it with two complementary experiments that use the same method but different models:

| | **Main reproduction** | **Zero-shot baseline** |
|---|---|---|
| Model | RankZephyr-7B (4-bit) | Qwen2.5-7B-Instruct (4-bit) |
| Trained for ranking? | **Yes**, on GPT-3.5 and GPT-4 rankings: a distilled RankGPT | **No**, a general chat model |
| Prompt | RankZephyr’s own template | The paper’s exact prompt and parser |
| Question it answers | Can GPT-4’s ranking skill be copied into a small open model? | Does the paper’s main claim hold: can a model rank with only a prompt? |
| Datasets | NovelEval, SciFact, NFCorpus, ArguAna | NovelEval |
| Scale | ≈ 2,050 queries, 3,898 windows | 21 queries × 5 shuffles |
| Folder | [`rankzephyr-testbed/`](rankzephyr-testbed/) | [`qwen-zero-shot/`](qwen-zero-shot/) |

## 2. Key findings

1. **The method works with open models on a laptop.** On SciFact and NFCorpus, RankZephyr gains **+6.4** and
   **+4.0** nDCG@10 over BM25, the same order of size as the paper’s GPT models (GPT-3.5: +2.5 and +4.9; GPT-4:
   +7.1 and +7.7).
2. **It beats the spring-course cross-encoder on all three class-testbed datasets**, with significance:
   +5.2 (SciFact), +1.4 (NFCorpus) and +8.2 (ArguAna) nDCG@10, all p < 0.05.
3. **On the paper’s own contamination-free test, NovelEval,** the general model reaches GPT-3.5’s level
   (**79.7** against 75.7) and the ranking-trained model almost reaches GPT-4 (**89.2** against 90.5).
4. **Training on GPT’s rankings matters, for the score and for the format.** Only **30%** of the general model’s
   answers were valid rankings, against **more than 99%** for RankZephyr. The paper’s parser silently repairs
   broken answers, so the score alone hides this.
5. **The paper’s distillation idea reproduces in direction:** a 22M-parameter student trained on ChatGPT’s
   rankings works (64.5 on SciFact); the same student trained on the usual labels collapses (21.6).
6. **It is not a free win.** About 13 hours of laptop GPU time for three datasets where the cross-encoder needs
   minutes, and no gain over plain BM25 on argument retrieval (ArguAna).

## 3. Background: re-ranking in search

Search engines usually work in two stages:

| Stage | Typical method | Role |
|---|---|---|
| 1. Retrieval | **BM25** (word matching) | Quickly find about 100 candidates among millions of documents |
| 2. Re-ranking | **Cross-encoder** (e.g. MiniLM, monoT5), trained on MS MARCO | Read each candidate with the query and put the best on top |

A cross-encoder is **pointwise**: it scores one document at a time and needs large labelled training data.
RankGPT replaces it with a chat LLM that is **listwise** (it sees several documents together and outputs their order)
and **zero-shot** (it is only prompted, never trained for the task).

The paper also raises a second question: if an LLM scores well on a public benchmark, is it ranking, or does it
**remember** the test set from its training data? This is why it introduces NovelEval.

## 4. What the paper did

All numbers in this section are copied from the paper (arXiv v3) and were checked digit by digit.

### 4.1 Three contributions

1. **Instructional permutation generation**, with a **sliding window** that lets a model with a limited context
   re-rank 100 passages.
2. **A broad evaluation** of ChatGPT and GPT-4 on TREC DL19 and DL20, eight BEIR datasets, Mr.TyDi in ten
   languages, and **NovelEval**, a new test set built after GPT-4’s release.
3. **Permutation distillation**: using ChatGPT’s rankings as training data for a small, cheap re-ranker.

### 4.2 The method: permutation generation with a sliding window

The model receives a query and 20 numbered passages and answers only with their order, for example
`[3] > [1] > [12] > … > [20]`. If it repeats an id, the repeat is dropped; if it forgets one, the missing passages
are appended in their previous order.

For 100 passages, a window of 20 slides **from the bottom of the BM25 list to the top**, moving 10 positions each
time: 9 model calls per query. Because consecutive windows overlap by 10, a relevant passage found low in the list
can climb a little in every window and end at the top.

![The sliding window: nine windows of 20 passages, step 10, from ranks 81–100 up to ranks 1–20](assets/figures/sliding-window.svg)

### 4.3 Three ways to ask an LLM to rank (paper, Table 4, TREC DL19, nDCG@10)

| Model | Relevance generation<br>(“is it relevant?”) | Query generation<br>(“could it produce the query?”) | **Permutation generation**<br>(ordering) |
|---|:-:|:-:|:-:|
| text-curie-001 (≈ 6.7B) | 41.53 | 49.76 | **54.21** |
| text-davinci-003 (≈ 175B) | 50.58 | 45.37 | **61.50** |
| gpt-3.5-turbo | not tested | not tested | **65.80** |
| gpt-4 | not tested | not tested | **75.59** |

Asking for an order works better than asking for scores. The chat models were tested with ordering only.

### 4.4 Main results (paper, Table 1, nDCG@10, all systems re-rank the same BM25 top 100)

| Re-ranker | Training | DL19 | DL20 | BEIR avg (8 sets) |
|---|---|:-:|:-:|:-:|
| BM25 alone | none | 50.58 | 47.96 | 43.42 |
| monoBERT (340M) | MS MARCO | 70.50 | 67.28 | 47.16 |
| monoT5 (3B) | MS MARCO | 71.83 | 68.89 | 51.36 |
| Cohere Rerank-v2 | commercial | 73.22 | 67.08 | 49.45 |
| gpt-3.5-turbo | prompt only | 65.80 | 62.91 | 49.37 |
| **gpt-4** † | prompt only | **75.59** | **70.56** | **53.68** |

† On BEIR, GPT-4 re-ranks only GPT-3.5’s top 30, to cut the cost to about a fifth.
GPT-4 beats the best supervised model by **+2.7** (TREC), **+2.3** (BEIR) and **+2.7** (Mr.TyDi); GPT-3.5 does not.

### 4.5 NovelEval (paper, Table 3)

21 questions about events after GPT-4’s release (June 2023), 20 Google-search passages each, labelled by hand
(0 / 1 / 2) and shuffled before re-ranking. The tested LLMs could not answer any question without the passages.

| System | nDCG@1 | nDCG@5 | nDCG@10 |
|---|:-:|:-:|:-:|
| BM25 | 33.33 | 45.96 | 55.77 |
| monoT5 (3B) | 83.33 | 78.38 | 84.62 |
| gpt-3.5-turbo | 76.19 | 74.15 | 75.71 |
| **gpt-4** | **85.71** | **87.49** | **90.45** |

### 4.6 Distillation (paper, Table 7, nDCG@10)

10,000 MS MARCO queries, 20 BM25 passages each, ranked by ChatGPT (about $40 of API calls); RankNet loss.

| Student trained on | Model | DL19 | DL20 | BEIR avg |
|---|---|:-:|:-:|:-:|
| MS MARCO labels | DeBERTa-large | 68.89 | 61.38 | 42.64 |
| **ChatGPT’s rankings** | **DeBERTa-large** | 70.66 | 67.15 | **53.03** |
| nothing (it is the teacher) | ChatGPT | 65.80 | 62.91 | 49.37 |
| MS MARCO labels | monoT5 (3B) | 71.83 | 68.89 | 51.36 |

The small student beats both its teacher and the 3B monoT5 on BEIR.

### 4.7 The authors’ own limitations

- The results rely on **closed models** behind a paid API; open models lagged behind in 2023.
- Only the **second stage** is studied: what BM25 misses can never be found.
- The method is **sensitive to the starting order**: from a random list, GPT-3.5 falls from 65.8 to 25.2 on DL19.
- It is **expensive**: GPT-4 is used on BEIR only over a short list.

The first limitation is exactly what our reproduction tests.

Full paper summary, including BEIR per dataset, Mr.TyDi and the order ablation:
[`docs/paper-summary.md`](docs/paper-summary.md).

## 5. Our reproduction

### 5.1 What we kept from the paper

- **The method:** permutation generation, window of 20, step 10, from the bottom of the list to the top.
- **The parsing rule:** repeated ids dropped, missing ids appended in their previous order. The zero-shot baseline
  calls the authors’ own functions (`create_permutation_instruction`, `receive_permutation`) without modification.
- **NovelEval exactly as in the paper:** the same 21 questions and passages, **randomly shuffled** before re-ranking,
  scored with nDCG@1/5/10.
- **Two of the paper’s BEIR datasets:** SciFact and NFCorpus.

### 5.2 What we changed, and why

| Paper | Ours | Why |
|---|---|---|
| gpt-3.5-turbo, gpt-4 (paid API) | RankZephyr-7B and Qwen2.5-7B, local, 4-bit | No API budget; must fit in 8 GB of GPU memory |
| Pyserini BM25 | The class testbed’s BM25 (rank-bm25, k1 = 1.2, b = 0.75, 200 words) | So our row compares directly with the rest of the class |
| BM25 top 100 | Top 50 (ArguAna: top 20) | Halves the cost: 4 windows per query instead of 9 |
| Passages up to 300 words | About 100–130 words (RankZephyr only) | RankZephyr’s hard 4,096-token context |
| TREC, 8 BEIR sets, Mr.TyDi | SciFact, NFCorpus, plus ArguAna | The datasets of the class testbed |
| The authors’ evaluation script | The class testbed’s shared scorer | The authors’ `trec_eval.py` does not run as shipped |

### 5.3 Making a 7B model fit on an 8 GB laptop

- **Model choice.** RankZephyr is open, runs locally, and was trained on the kind of rankings the paper produces,
  so it is the closest open stand-in for GPT-4. In 4-bit it fits in 8 GB.
- **Context limit.** Prompts beyond 4,096 tokens came back as garbage (`[ > [ > [`, 85% of ids missing); prompts up
  to 3.7k tokens always worked. Passages are therefore cut to a common word cap per window.
- **Memory.** Reading a 4k-token prompt at once peaked at 9.4 GB; Windows spilled into system memory and a window
  took 180–220 s. Reading the prompt in chunks of 512 tokens kept the peak at 4.9 GB and a window at **13.7 s**.
- **Ollama’s default context (4,096 tokens) silently truncates prompts.** The Qwen script sets 8,192 explicitly;
  all 21 NovelEval prompts (mean 4,590 tokens, max 5,684) fit, so the paper’s 300-word passages are kept.

### 5.4 A trap we fell into

NovelEval’s `data.json` stores each question’s passages in the order they were collected, which is **already sorted
by relevance**: it scores 65.0 nDCG@10 before any re-ranking, against 38.9 on average for a random order. Our first
Qwen run started from it (65.0 → 78.1) and looked better than it was. We reran everything from random shuffles, as
the paper does, and kept the first run only as a documented mistake.

## 6. Results

### 6.1 NovelEval

![NovelEval nDCG@10: GPT-4 90.5, RankZephyr 89.2, Qwen2.5-7B 79.7, GPT-3.5 75.7, BM25 55.8](assets/figures/noveleval-ndcg10.svg)

| System | Input order | nDCG@1 | nDCG@5 | nDCG@10 |
|---|---|:-:|:-:|:-:|
| BM25 (paper) | not applicable | 33.33 | 45.96 | 55.77 |
| BM25 (ours, one index per question) | not applicable | 30.95 | 43.92 | 55.36 |
| Cross-encoder MiniLM-L6 (ours) | not applicable | 73.81 | 72.94 | 77.08 |
| gpt-3.5-turbo (paper) | shuffled | 76.19 | 74.15 | 75.71 |
| **Qwen2.5-7B, paper’s prompt (ours)** | shuffled, 5 seeds | 81.43 ± 1.99 | 76.92 ± 2.61 | **79.67 ± 2.80** |
| **RankZephyr-7B 4-bit (ours)** | shuffled, 3 seeds | 87.30 ± 2.97 | 87.09 ± 1.74 | **89.17 ± 0.78** |
| RankZephyr-7B 4-bit (ours) | BM25 | 83.33 | 85.22 | 88.89 |
| RankZephyr-7B 4-bit (ours) | released | 92.86 | 88.25 | 89.46 |
| RankZephyr-7B full precision (RankZephyr paper) | released | 92.86 | 86.15 | 89.34 |
| gpt-4 (paper) | shuffled | 85.71 | 87.49 | 90.45 |

- Our BM25 (55.4) matches the paper’s (55.8): data and scoring are right.
- 4-bit quantisation costs nothing measurable here (89.46 against 89.34 in full precision).
- For RankZephyr, the input order moves nDCG@10 by less than one point (one window of 20, so nothing has to climb).

### 6.2 Zero-shot baseline in detail (Qwen2.5-7B)

| Seed | nDCG@10 before (shuffled) | nDCG@10 after | Complete rankings | Repeated id | Missing id | Stopped early |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 0 | 40.41 | 77.63 | 4 / 21 | 13 | 17 | 5 |
| 1 | 43.78 | 83.18 | 6 / 21 | 7 | 15 | 9 |
| 2 | 42.97 | 82.04 | 9 / 21 | 6 | 12 | 6 |
| 3 | 40.84 | 78.77 | 9 / 21 | 6 | 12 | 7 |
| 4 | 39.86 | 76.76 | 4 / 21 | 10 | 17 | 7 |
| **All** | **41.57 ± 1.71** | **79.67 ± 2.80** | **32 / 105** | 42 | 73 | 34 |

- 99 of the 105 query–seed pairs improved; averaged over seeds the gain is **+38.1 points** (paired t = 10.9,
  permutation p < 0.00001).
- No answer used an out-of-range id or hit the 300-token answer cap.
- About 7 s per call on the laptop (2.6 s reading the prompt, 2.1 s writing the answer).

### 6.3 The class testbed (main result)

![Class testbed nDCG@10 for BM25, the spring cross-encoder and RankZephyr on SciFact, NFCorpus and ArguAna](assets/figures/testbed-ndcg10.svg)

| Dataset | Queries | BM25 | Cross-encoder | RankZephyr | Δ vs. cross-encoder [95% CI] | p |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| SciFact | 300 | 67.6 | 68.8 | **74.0** | +5.2 [+2.3, +8.1] | 0.0006 |
| NFCorpus | 323 | 32.1 | 34.7 | **36.1** | +1.4 [+0.2, +2.6] | 0.026 |
| ArguAna | 1,406 | 51.6 | 42.2 | **50.4** | +8.2 [+6.2, +10.0] | < 0.001 |

Scored by the testbed’s shared script on all test queries (paired t-test, bootstrap 95% CI). Against BM25:
SciFact +6.4 (p = 2·10⁻⁵), NFCorpus +4.0 (p = 6·10⁻¹⁰), ArguAna about −1 (not significant).

### 6.4 Our gains compared with the paper’s

Our BM25 and the paper’s are different programs, so we compare the gain each re-ranker adds over its own BM25:

| Dataset | Ours: BM25 → RankZephyr | Our gain | Paper: GPT-3.5 gain | Paper: GPT-4 gain |
|---|:-:|:-:|:-:|:-:|
| SciFact | 67.6 → 74.0 | **+6.4** | +2.5 | +7.1 |
| NFCorpus | 32.1 → 36.1 | **+4.0** | +4.9 | +7.7 |
| ArguAna | 51.6 → 50.4 | about −1 | not in the paper | not in the paper |

### 6.5 What the model actually did (RankZephyr)

| Dataset | Valid rankings | Windows missing an id | Words kept per passage (median) | Share of each passage read |
|---|:-:|:-:|:-:|:-:|
| SciFact | 99.9% | 1.7% | 102 | 57% |
| NFCorpus | 100% | 1.0% | 112 | 60% |
| ArguAna | 99.6% | 0.7% | 133 | 78% |

RankZephyr beats the cross-encoder while reading only about 60% of the text the cross-encoder reads.

### 6.6 Distillation at small scale

MiniLM-L6 student (22M parameters), RankNet loss, the paper’s released ChatGPT rankings of 10K MS MARCO queries.

| Model | SciFact | NFCorpus | ArguAna | NovelEval |
|---|:-:|:-:|:-:|:-:|
| Cross-encoder (MiniLM-L6 trained on all of MS MARCO) | 68.8 | 34.7 | 42.2 | 77.1 |
| **Student on ChatGPT’s rankings** | **64.5** | **33.6** | 27.9 | 72.5 |
| Student on MS MARCO labels, same queries | 21.6 | 22.4 | 2.5 | 42.1 |

Same direction as the paper; our much smaller student stays below the cross-encoder.

### 6.7 Ways to ask a small model (Flan-T5-large, 780M, 100 SciFact queries)

| Method | nDCG@10 | Calls per query |
|---|:-:|:-:|
| Relevance generation (yes / no) | 51.50 | 2 |
| Query generation | 70.17 | 2 |
| Permutation generation (windows of 4) | 68.32 | 120 |
| Pairwise, bubblesort (best) | 75.90 | 339 |
| *BM25 on these queries* | *71.65* | none |

Relevance generation is the worst, as in the paper; at this size the listwise method does not beat BM25. All eight
methods: [`docs/results.md`](docs/results.md#8-ways-to-ask-a-small-model-flan-t5-large-780m).

### 6.8 Cost

| | Per window | Full run |
|---|:-:|:-:|
| RankZephyr-7B, laptop GPU (8 GB) | 13.5 s | ≈ 13 h for SciFact, NFCorpus and ArguAna (3,898 windows) |
| Qwen2.5-7B through Ollama | 7.0 s | ≈ 2.5 min for 21 NovelEval queries |
| Cross-encoder (spring course) | not measured | minutes for the same candidates |

Every number, with its source: [`docs/results.md`](docs/results.md). In one machine-readable table:
[`results/summary.csv`](results/summary.csv).

## 7. Analysis: what we learned

- **The paper’s method transfers to open models.** With a 7B model on a laptop, the gain over BM25 is of the same
  size as with the paper’s GPT models, and it is significant on the class testbed.
- **Zero-shot works, but distillation is what makes it reliable.** A general model with the paper’s exact prompt
  reaches GPT-3.5’s level, but breaks the output format in 70% of its answers. A model trained on GPT’s rankings adds
  about ten points on NovelEval and almost never breaks the format. In practice, the paper’s third contribution
  (distillation) is what makes its first one (prompting) usable with small models.
- **Listwise ranking needs a large model.** With 780M parameters (Flan-T5), the listwise method does not beat BM25;
  with 7B it beats a trained cross-encoder.
- **Shorter passages still work, but cost something.** RankZephyr wins while reading about 60% of each abstract, yet
  one of our clear failures comes exactly from an evidence sentence that was cut.
- **Data details matter.** A pre-sorted input order made our first run look 13 points better than it was; a
  50-query subset pointed the wrong way on NFCorpus. Full runs and the paper’s exact protocol are essential.
- **Argument retrieval is a weak spot.** On ArguAna, as on the paper’s Touche, plain BM25 is hard to beat.

## 8. Limitations: what did not work

1. **The main model is a distilled RankGPT.** Its strong results support the paper’s distillation idea more than
   its zero-shot claim; the zero-shot baseline tests that claim, but only on NovelEval.
2. **RankZephyr reads only part of each passage** (4,096-token context): about 57% of each SciFact abstract.
3. **Top 50, not top 100** (ArguAna: top 20). The effect was not measured.
4. **No win over BM25 on ArguAna.**
5. **Slow:** about 13 hours of laptop GPU time for three datasets.
6. **Memorisation cannot be ruled out:** BEIR may be in RankZephyr’s training data, both models are newer than
   NovelEval, and some of Qwen’s closed-book answers match the reference answers.
7. **Small and partial coverage:** NovelEval has 21 questions; TREC DL19 and DL20 were not run.
8. **Not fully repeatable:** Qwen gave slightly different answers to the same prompt at temperature 0 with a fixed
   seed (same score).
9. **The authors’ evaluation script does not run as shipped**; we scored with `pytrec_eval` and the testbed’s scorer.
10. **One open number:** ArguAna BM25 is 51.6 in the testbed’s table and 51.43 in the RankZephyr report’s own test.

Details: [`docs/limitations.md`](docs/limitations.md).

## 9. Reproducibility

Every model answer of both experiments is saved, so most results can be checked **without a GPU**.

| Level | What it does | Time | Needs |
|---|---|:-:|---|
| **1. Check** | Rebuild the Qwen tables from the saved logs and compare with this page | 1 min | Python 3.10+ |
| **2. Rebuild** | Rebuild the RankZephyr tables and NovelEval from its window cache | minutes | Python, its requirements |
| **3. Rerun** | Run the models yourself | 15 min (Qwen) to 13 h (RankZephyr) | GPU with ≈ 6 GB free |

**Level 1, in one minute:**

```bash
git clone https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction.git
cd rankgpt-open-llm-reproduction
python scripts/summarize_qwen.py --check
```

**Level 3, the zero-shot baseline:**

```bash
ollama pull qwen2.5:7b
pip install -r qwen-zero-shot/requirements.txt
cd qwen-zero-shot
python run_noveleval_local.py                               # one query: check that everything works
python run_noveleval_local.py --limit 21 --shuffle-seed 0   # repeat for seeds 0 to 4
```

The same check as level 1 runs automatically on GitHub after every push (badge at the top).
Step-by-step guide for all levels: [`docs/how-to-reproduce.md`](docs/how-to-reproduce.md).

## 10. Environment

| | Main reproduction | Zero-shot baseline |
|---|---|---|
| GPU | NVIDIA RTX 4060 laptop, 8 GB | NVIDIA RTX 5060 laptop, 8 GB |
| OS | Windows | Windows 11 |
| Python | 3.11 | 3.12 |
| Model runtime | Hugging Face Transformers + bitsandbytes (4-bit NF4) | Ollama 0.40 (Q4_K_M) |
| Model | `castorini/rank_zephyr_7b_v1_full` (14 GB download) | `qwen2.5:7b` (4.7 GB download) |
| Decoding | greedy | temperature 0, seed 0, max 300 new tokens |
| Context | 4,096 tokens | 8,192 tokens |
| Scoring | class testbed (`pytrec_eval`, paired t-test, bootstrap CI) | `pytrec_eval` |

## 11. Repository structure

```
.
├── README.md                  this page
├── CHANGELOG.md               what changed, and when
├── CITATION.cff               how to cite this repository
├── LICENSE                    Apache 2.0
│
├── docs/                      the project explained in detail (start with docs/README.md)
├── results/                   all headline numbers in one CSV table
├── assets/figures/            the figures on this page (SVG, light and dark mode)
│
├── rankzephyr-testbed/        MAIN REPRODUCTION: RankZephyr, class testbed, distillation, prompting study
│   ├── REPORT.md              full report of this part
│   ├── pair13-submission/     the folder submitted to the class testbed (pairs/13-rankgpt)
│   └── rankgpt-repro/         research code, saved model answers, result files
├── qwen-zero-shot/            ZERO-SHOT BASELINE: Qwen2.5-7B with the paper's exact prompt
│   ├── run_noveleval_local.py, closed_book_noveleval.py
│   ├── results/               one log per run, with every raw model answer
│   └── NOTES.md               lab notes: every number, timing and problem
│
├── demo/                      the three live-demo queries and how to run them
├── slides/                    the presentation: outline, speaker script, deck source
├── scripts/                   tools that rebuild the results tables from the saved logs
├── data/                      where each dataset comes from and how to get it
├── upstream/RankGPT-main/     the paper authors' original code, unchanged
└── .github/workflows/         automatic checks on every push
```

## 12. Documentation

| Document | What it answers |
|---|---|
| [Paper summary](docs/paper-summary.md) | What did the paper do and find? (all its key tables) |
| [Setup and deviations](docs/reproduction-setup.md) | What did we keep, what did we change, and why? |
| [Results](docs/results.md) | All our numbers, next to the paper’s |
| [Dataset coverage](docs/datasets-coverage.md) | Which datasets did the paper use, and which did we? |
| [Limitations](docs/limitations.md) | What did not work? |
| [How to reproduce](docs/how-to-reproduce.md) | How do I check or rerun everything? |
| [Prepared answers](docs/discussant-qa.md) | Short answers to the questions we expect |
| [Glossary](docs/glossary.md) | BM25, nDCG@10, cross-encoder, zero-shot, … |
| [Timeline](docs/project-timeline.md) | What was done when? |
| [Demo](demo/README.md) | The three demo queries: a win, a failure, and a question from the room |
| [Slides](slides/README.md) | Outline and word-for-word speaker script |

## 13. FAQ

**Is this really RankGPT?**
It is the paper’s method (permutation generation with a sliding window) with open models instead of GPT. The main
model, RankZephyr, was trained on GPT’s rankings, so it is a distilled RankGPT; the zero-shot baseline, Qwen2.5-7B,
uses the paper’s exact prompt and code with a model never trained for ranking.

**Why not use GPT-3.5 or GPT-4?**
No API budget. The point of this reproduction is precisely whether the method works without one.

**Why are your scores not directly comparable with the paper’s on SciFact and NFCorpus?**
We use the class testbed’s BM25, the top 50 and shorter passages. We therefore compare the **gain over BM25**
(section 6.4), and compare directly only with systems run on the same testbed.

**Why top 50 instead of top 100?**
To halve the cost on a laptop (4 windows per query instead of 9). Passages at ranks 51–100 cannot move up; we did not
measure the effect.

**Can I check your numbers without a GPU?**
Yes: `python scripts/summarize_qwen.py --check` rebuilds the Qwen tables from the saved logs, and the RankZephyr
tables can be rebuilt from its saved windows (section 9).

**Did the models see the test data?**
We cannot rule it out (section 8). A closed-book check shows that Qwen already knows some NovelEval answers.

## 14. Acknowledgements

- **The paper and its code:** Weiwei Sun, Lingyong Yan, Xinyu Ma, Pengjie Ren, Dawei Yin, Zhaochun Ren and
  co-authors; [github.com/sunnweiwei/RankGPT](https://github.com/sunnweiwei/RankGPT), included unchanged in
  [`upstream/`](upstream/) under Apache 2.0.
- **RankZephyr:** Pradeep, Sharifymoghaddam and Lin (University of Waterloo), `castorini/rank_zephyr_7b_v1_full`.
- **Qwen2.5:** the Qwen team, Alibaba Cloud; served locally with [Ollama](https://ollama.com).
- **llm-rankers** (Zhuang et al.), vendored and patched in `rankzephyr-testbed/rankgpt-repro/third_party/`.
- **Class testbed and seminar:** Kim Gerdes, IR 2, Université Paris-Saclay
  ([github.com/kimgerdes/ir2-testbed](https://github.com/kimgerdes/ir2-testbed)).
- **AI assistance:** parts of the code and documentation were written with the help of an AI coding assistant.
  All numbers come from logged runs in this repository and can be checked against the saved model answers.

## 15. License and citation

Our code is released under the [Apache 2.0 licence](LICENSE). The authors’ code in `upstream/` keeps its own Apache
2.0 licence. To cite this repository, use GitHub’s **“Cite this repository”** button ([`CITATION.cff`](CITATION.cff)).
Please also cite the original paper:

```bibtex
@article{Sun2023IsCG,
  title   = {Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agent},
  author  = {Weiwei Sun and Lingyong Yan and Xinyu Ma and Pengjie Ren and Dawei Yin and Zhaochun Ren},
  journal = {ArXiv},
  year    = {2023},
  volume  = {abs/2304.09542}
}
```
