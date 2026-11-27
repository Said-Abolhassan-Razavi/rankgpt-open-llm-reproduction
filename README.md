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

- [Overview](#overview)
- [Key findings](#key-findings)
- [The method](#the-method)
- [Results](#results)
- [Quick start](#quick-start)
- [Repository structure](#repository-structure)
- [Documentation](#documentation)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [License and citation](#license-and-citation)

## Overview

The paper shows that a chat model such as GPT-4 can re-rank search results **with only a prompt and no training**,
and beat re-rankers trained on large labelled datasets. We had no budget for the OpenAI API, so we reproduced the
method with **open 7B models running locally on 8 GB laptop GPUs**, in two complementary experiments:

| | **Main reproduction** | **Zero-shot baseline** |
|---|---|---|
| Model | RankZephyr-7B (4-bit) | Qwen2.5-7B-Instruct (4-bit) |
| Trained for ranking? | **Yes**, on GPT-3.5 and GPT-4 rankings: a distilled RankGPT | **No**, a general chat model |
| Prompt | RankZephyr’s own template | The paper’s exact prompt and parser |
| Question it answers | Can GPT-4’s ranking skill be copied into a small open model? | Does the paper’s claim hold: can a model rank with only a prompt? |
| Datasets | NovelEval, SciFact, NFCorpus, ArguAna | NovelEval |
| Folder | [`rankzephyr-testbed/`](rankzephyr-testbed/) | [`qwen-zero-shot/`](qwen-zero-shot/) |

## Key findings

1. **The method works with open models on a laptop.** On SciFact and NFCorpus, RankZephyr gains +6.4 and +4.0
   nDCG@10 over BM25, the same size as the paper’s GPT models (GPT-3.5: +2.5, +4.9; GPT-4: +7.1, +7.7).
2. **It beats the spring-course cross-encoder on all three class-testbed datasets**, significantly
   (+5.2, +1.4, +8.2 nDCG@10; all p < 0.05).
3. **Training on GPT’s rankings matters.** On NovelEval the general model reaches GPT-3.5’s level (79.7), the
   ranking-trained model almost GPT-4’s (89.2 against 90.5).
4. **A general model often breaks the output format.** Only 30% of Qwen’s answers are valid rankings, against more
   than 99% for RankZephyr; the paper’s parser repairs the rest silently.
5. **It is not a free win.** About 13 hours of laptop GPU time for three datasets, and no gain over plain BM25 on
   argument retrieval (ArguAna). See [what did not work](docs/limitations.md).

## The method

Show the model a query and 20 numbered passages, and ask for their order (`[3] > [1] > [12] > …`). To re-rank the
BM25 top 100, a window of 20 slides from the bottom of the list to the top in steps of 10.

![The sliding window: nine windows of 20 passages, step 10, from ranks 81–100 up to ranks 1–20](assets/figures/sliding-window.svg)

## Results

### NovelEval: the paper’s own test

21 questions written after GPT-4’s release, 20 passages each, shuffled before re-ranking.

![NovelEval nDCG@10: GPT-4 90.5, RankZephyr 89.2, Qwen2.5-7B 79.7, GPT-3.5 75.7, BM25 55.8](assets/figures/noveleval-ndcg10.svg)

| System | nDCG@1 | nDCG@5 | nDCG@10 |
|---|:-:|:-:|:-:|
| BM25 (paper) | 33.33 | 45.96 | 55.77 |
| gpt-3.5-turbo (paper) | 76.19 | 74.15 | 75.71 |
| **Qwen2.5-7B, paper’s prompt (ours, 5 shuffles)** | 81.43 ± 1.99 | 76.92 ± 2.61 | **79.67 ± 2.80** |
| **RankZephyr-7B (ours, 3 shuffles)** | 87.30 ± 2.97 | 87.09 ± 1.74 | **89.17 ± 0.78** |
| gpt-4 (paper) | 85.71 | 87.49 | 90.45 |

### Class testbed: shared scorer, all test queries

RankZephyr re-ranks the BM25 top 50 (ArguAna: top 20), compared with the spring-course cross-encoder.

![Class testbed nDCG@10 for BM25, the spring cross-encoder and RankZephyr on SciFact, NFCorpus and ArguAna](assets/figures/testbed-ndcg10.svg)

| Dataset | Queries | BM25 | Cross-encoder | RankZephyr | Δ vs. cross-encoder [95% CI] | p |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| SciFact | 300 | 67.6 | 68.8 | **74.0** | +5.2 [+2.3, +8.1] | 0.0006 |
| NFCorpus | 323 | 32.1 | 34.7 | **36.1** | +1.4 [+0.2, +2.6] | 0.026 |
| ArguAna | 1,406 | 51.6 | 42.2 | **50.4** | +8.2 [+6.2, +10.0] | < 0.001 |

All numbers, with their sources: [`docs/results.md`](docs/results.md). In one machine-readable table:
[`results/summary.csv`](results/summary.csv).

## Quick start

**Check every Qwen number from the saved logs, in one minute, with no GPU and no extra package:**

```bash
git clone https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction.git
cd rankgpt-open-llm-reproduction
python scripts/summarize_qwen.py --check
```

**Run the zero-shot baseline yourself** (a GPU with about 5 GB free and [Ollama](https://ollama.com)):

```bash
ollama pull qwen2.5:7b
pip install -r qwen-zero-shot/requirements.txt
cd qwen-zero-shot
python run_noveleval_local.py --limit 21 --shuffle-seed 0
```

Everything else, including the RankZephyr runs: [`docs/how-to-reproduce.md`](docs/how-to-reproduce.md).

## Repository structure

```
.
├── README.md                  this page
├── CHANGELOG.md               what changed, and when
├── CITATION.cff               how to cite this repository
├── LICENSE                    Apache 2.0
│
├── docs/                      everything explained in plain words (start with docs/README.md)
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

## Documentation

| Document | What it answers |
|---|---|
| [Paper summary](docs/paper-summary.md) | What did the paper do and find? (with its tables) |
| [Setup and deviations](docs/reproduction-setup.md) | What did we keep, what did we change, and why? |
| [Results](docs/results.md) | All our numbers, next to the paper’s |
| [Dataset coverage](docs/datasets-coverage.md) | Which datasets did the paper use, and which did we? |
| [Limitations](docs/limitations.md) | What did not work? |
| [How to reproduce](docs/how-to-reproduce.md) | How do I check or rerun everything? |
| [Prepared answers](docs/discussant-qa.md) | Short answers to the questions we expect |
| [Glossary](docs/glossary.md) | BM25, nDCG@10, cross-encoder, zero-shot, … |

## Team

| | Main contributions |
|---|---|
| **Zening Wang** | Main reproduction with RankZephyr-7B: NovelEval, the full class testbed (SciFact, NFCorpus, ArguAna), distillation with a MiniLM student, the comparison of eight prompting methods with Flan-T5, the class-testbed submission and the demo script |
| **Said Abolhassan Razavi** | Zero-shot baseline with Qwen2.5-7B and the paper’s exact code: NovelEval with five shuffle seeds, output-format analysis, closed-book contamination check; presentation slides and speaker script; this repository and its documentation |

## Acknowledgements

- **The paper and its code:** Weiwei Sun, Lingyong Yan, Xinyu Ma, Pengjie Ren, Dawei Yin, Zhaochun Ren and
  co-authors; [github.com/sunnweiwei/RankGPT](https://github.com/sunnweiwei/RankGPT), included unchanged in
  [`upstream/`](upstream/) under Apache 2.0.
- **RankZephyr:** Pradeep, Sharifymoghaddam and Lin (University of Waterloo), `castorini/rank_zephyr_7b_v1_full`.
- **llm-rankers** (Zhuang et al.), vendored and patched in `rankzephyr-testbed/rankgpt-repro/third_party/`.
- **Class testbed and seminar:** Kim Gerdes, IR 2, Université Paris-Saclay
  ([github.com/kimgerdes/ir2-testbed](https://github.com/kimgerdes/ir2-testbed)).
- **AI assistance:** parts of the code and documentation were written with the help of an AI coding assistant.
  All numbers come from logged runs in this repository and can be checked against the saved model answers.

## License and citation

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
