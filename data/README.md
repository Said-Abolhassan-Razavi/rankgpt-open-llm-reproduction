# Data

No dataset is stored in this folder: each one is either small and already in the repository, or downloaded by the
code that uses it.

| Dataset | Used by | Where it is | Size |
|---|---|---|---|
| **NovelEval** (21 questions, 20 labelled passages each) | both experiments | [`../upstream/RankGPT-main/NovelEval/`](../upstream/RankGPT-main/NovelEval/), from the paper’s repository | 0.8 MB |
| **SciFact, NFCorpus, ArguAna** (BEIR test sets) | main reproduction | downloaded by the class testbed (`testbed.py`) from the BEIR server into `ir2-testbed/data/` | about 30 MB |
| **BM25 candidates** (testbed BM25, top 100, 200-word texts) | main reproduction | rebuilt by `rankzephyr-testbed/rankgpt-repro/scripts/01b_candidates_from_testbed.py` | about 84 MB |
| **MS MARCO 10K queries and ChatGPT’s permutations** | distillation | links in the paper’s repository ([`../upstream/RankGPT-main/README.md`](../upstream/RankGPT-main/README.md)), unpacked into `rankzephyr-testbed/rankgpt-repro/data/raw/marco10k/` | 117 MB |

## NovelEval files

| File | Format |
|---|---|
| `queries.tsv` | query id, question |
| `corpus.tsv` | passage id (`<query>-<n>`), text |
| `qrels.txt` | TREC qrels: query id, Q0, passage id, grade (0, 1 or 2) |
| `data.json` | the same, grouped by query |

**Warning:** in `data.json` the passages of each question are stored in the order they were collected, which is
already sorted by relevance (65.0 nDCG@10 before any re-ranking, against 38.9 for a random order). The paper
shuffles the passages before re-ranking; so do our scripts (`--shuffle-seed`).

## The class testbed

[github.com/kimgerdes/ir2-testbed](https://github.com/kimgerdes/ir2-testbed): the shared data, BM25 and baselines,
and the scoring script (nDCG@10, Recall@100, paired t-test, bootstrap 95% CI) used for every pair in the seminar.
