# RankGPT, reproduced on a laptop

[![checks](https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction/actions/workflows/checks.yml/badge.svg)](https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction/actions/workflows/checks.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2304.09542-b31b1b.svg)](https://arxiv.org/abs/2304.09542)

A reproduction of **“Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents”**
([Sun et al., EMNLP 2023](https://arxiv.org/abs/2304.09542), Outstanding Paper Award), made for the
Information Retrieval 2 seminar at Université Paris-Saclay (paper 13, presented on 27 November 2026).

The paper shows that a chat model such as GPT-4 can re-rank search results **with only a prompt and no
training**, and beat re-rankers trained on large labelled datasets. We had no budget for the OpenAI API, so we
reproduced the method with **open 7B models running locally on 8 GB laptop GPUs**.

**Authors:** Said Abolhassan Razavi and Zening Wang (pair 13).

---

## In one minute

The method (“permutation generation”): show the model a query and 20 numbered passages, and ask it to write
them in order of relevance, for example `[3] > [1] > [12] > …`. To re-rank 100 passages, a window of 20 slides
from the bottom of the BM25 list to the top in steps of 10.

![The sliding window: nine windows of 20 passages, step 10, from ranks 81–100 up to ranks 1–20](assets/figures/sliding-window.svg)

We ran this method with **two different open models**, because they answer two different questions:

| | **Main reproduction** | **Zero-shot baseline** |
|---|---|---|
| Model | RankZephyr-7B (4-bit) | Qwen2.5-7B-Instruct (4-bit) |
| Trained for ranking? | **Yes**, on GPT-3.5 and GPT-4 rankings: a distilled RankGPT | **No**, a general chat model |
| Prompt | RankZephyr’s own template | The paper’s exact prompt and parser |
| Question it answers | Can GPT-4’s ranking skill be copied into a small open model? | Does the paper’s claim hold: can a model rank with only a prompt? |
| Datasets | NovelEval, SciFact, NFCorpus, ArguAna | NovelEval |
| Done by | Zening | Said |
| Folder | [`rankzephyr-testbed/`](rankzephyr-testbed/) | [`qwen-zero-shot/`](qwen-zero-shot/) |

## Main results

**NovelEval** (the paper’s own test of 21 questions written after GPT-4’s release; nDCG@10, passages shuffled):

![NovelEval nDCG@10: GPT-4 90.5, RankZephyr 89.2, Qwen2.5-7B 79.7, GPT-3.5 75.7, BM25 55.8](assets/figures/noveleval-ndcg10.svg)

| System | nDCG@10 |
|---|:-:|
| BM25 (paper) | 55.77 |
| gpt-3.5-turbo (paper) | 75.71 |
| **Qwen2.5-7B, paper’s prompt (ours, 5 shuffles)** | **79.67 ± 2.80** |
| **RankZephyr-7B (ours, 3 shuffles)** | **89.17 ± 0.78** |
| gpt-4 (paper) | 90.45 |

**Class testbed** (shared scorer, all test queries, nDCG@10 × 100, RankZephyr re-ranking the BM25 top 50; ArguAna top 20):

![Class testbed nDCG@10 for BM25, the spring cross-encoder and RankZephyr on SciFact, NFCorpus and ArguAna](assets/figures/testbed-ndcg10.svg)

| Dataset | BM25 | Cross-encoder (spring course) | RankZephyr | Δ vs. cross-encoder [95% CI] | p |
|---|:-:|:-:|:-:|:-:|:-:|
| SciFact (300 q) | 67.6 | 68.8 | **74.0** | +5.2 [+2.3, +8.1] | 0.0006 |
| NFCorpus (323 q) | 32.1 | 34.7 | **36.1** | +1.4 [+0.2, +2.6] | 0.026 |
| ArguAna (1,406 q) | 51.6 | 42.2 | **50.4** | +8.2 [+6.2, +10.0] | < 0.001 |

What this means, in short:

- **The method works with open models on a laptop.** On SciFact and NFCorpus our gains over BM25 (+6.4, +4.0)
  are of the same size as the paper’s GPT models (GPT-3.5: +2.5, +4.9; GPT-4: +7.1, +7.7).
- **Training on GPT’s rankings matters a lot.** On NovelEval the general model reaches GPT-3.5’s level (79.7),
  the ranking-trained model almost GPT-4’s (89.2). And only **30%** of the general model’s answers are valid
  rankings, against **more than 99%** for RankZephyr.
- **It is not a free win.** It is slow (about 13 hours for the three testbed datasets) and on ArguAna it does
  not beat plain BM25. See [what did not work](docs/limitations.md).

All numbers, with their sources, are in [`docs/results.md`](docs/results.md).

## Repository map

```
.
├── README.md                 this page
├── LICENSE                   Apache 2.0 (our code)
├── CITATION.cff              how to cite this repository (GitHub's "Cite this repository" button)
├── .github/workflows/        automatic checks on every push (no GPU needed)
├── assets/figures/           the figures on this page (SVG, light and dark mode)
├── data/                     where each dataset comes from and how to get it
├── scripts/                  tools that rebuild the results tables from the saved logs
├── docs/                     everything explained in plain words
│   ├── paper-summary.md      what the paper did, with its tables
│   ├── reproduction-setup.md what we kept from the paper and what we changed, and why
│   ├── results.md            every result, ours and the paper's, side by side
│   ├── datasets-coverage.md  which datasets the paper used and which we used
│   ├── limitations.md        what did not work
│   └── discussant-qa.md      short answers to the questions we expect
├── rankzephyr-testbed/       MAIN REPRODUCTION (Zening): RankZephyr, class testbed, distillation, prompting study
│   ├── REPORT.md             full report of this part
│   ├── pair13-submission/    the folder submitted to the class testbed (pairs/13-rankgpt)
│   └── rankgpt-repro/        research code, model answers (cache), result files
├── qwen-zero-shot/           ZERO-SHOT BASELINE (Said): Qwen2.5-7B with the paper's exact prompt
│   ├── run_noveleval_local.py, closed_book_noveleval.py
│   ├── results/              one log per run, with every raw model answer
│   └── NOTES.md              lab notes: every number, timing and problem
├── slides/                   the presentation: outline and speaker script
└── upstream/RankGPT-main/    the paper authors' original code, unchanged (Apache 2.0)
```

## How to run

Each part has its own instructions:

- **Zero-shot baseline (Qwen):** [`qwen-zero-shot/README.md`](qwen-zero-shot/README.md). Needs
  [Ollama](https://ollama.com) and about 5 GB of GPU memory; 21 queries take about 2.5 minutes.
- **Main reproduction (RankZephyr):** [`rankzephyr-testbed/rankgpt-repro/README.md`](rankzephyr-testbed/rankgpt-repro/README.md)
  and [`rankzephyr-testbed/pair13-submission/README.md`](rankzephyr-testbed/pair13-submission/README.md).
  Every model answer is saved, so all tables can be rebuilt **without a GPU**.
- **Class testbed:** [github.com/kimgerdes/ir2-testbed](https://github.com/kimgerdes/ir2-testbed), where our row
  lives in `pairs/13-rankgpt`.
- **Check the numbers without a GPU:** `python scripts/summarize_qwen.py --check` rebuilds the Qwen tables from the
  saved logs; the same check runs automatically on GitHub after every push.

## Credits

- **The paper and its code:** Weiwei Sun, Lingyong Yan, Xinyu Ma, Pengjie Ren, Dawei Yin, Zhaochun Ren and
  co-authors. Their code is in [`upstream/RankGPT-main`](upstream/RankGPT-main), from
  [github.com/sunnweiwei/RankGPT](https://github.com/sunnweiwei/RankGPT), unchanged, under Apache 2.0.
- **RankZephyr:** Pradeep, Sharifymoghaddam and Lin (University of Waterloo), `castorini/rank_zephyr_7b_v1_full`.
- **llm-rankers** (Zhuang et al.), vendored and patched in `rankzephyr-testbed/rankgpt-repro/third_party/`.
- **Class testbed and seminar:** Kim Gerdes, IR 2, Université Paris-Saclay.
- **AI assistance:** both parts were built with the help of Claude Code, an AI coding assistant. All numbers come
  from logged runs in this repository and can be checked against the saved model answers.

## Citation

As given by the authors in their repository:

```bibtex
@article{Sun2023IsCG,
  title   = {Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agent},
  author  = {Weiwei Sun and Lingyong Yan and Xinyu Ma and Pengjie Ren and Dawei Yin and Zhaochun Ren},
  journal = {ArXiv},
  year    = {2023},
  volume  = {abs/2304.09542}
}
```
