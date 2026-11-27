# Results at a glance

[`summary.csv`](summary.csv) holds every headline number of this project, ours and the paper’s, in one table that a
spreadsheet or pandas can read directly.

| Column | Meaning |
|---|---|
| `dataset` | NovelEval, SciFact, NFCorpus or ArguAna |
| `system` | The re-ranker (or BM25 alone) |
| `source` | `paper` (Sun et al. 2023, arXiv v3) or `ours` |
| `model_type` | lexical, trained re-ranker, prompted LLM (API), general LLM (local), ranking-trained LLM (local) |
| `metric`, `value` | nDCG@10 × 100 |
| `sd`, `runs` | Standard deviation over shuffle seeds, and the number of runs it is computed from |
| `n_queries` | Test queries scored |
| `depth` | How many BM25 candidates were re-ranked (the rest keep their BM25 order) |
| `notes` | Table of the paper, input order, or the comparison with the cross-encoder (Δ [95% CI], p) |

```python
import pandas as pd
df = pd.read_csv("results/summary.csv")
print(df[df.dataset == "NovelEval"][["system", "source", "value", "sd"]])
```

The detailed results, with explanations, are in [`../docs/results.md`](../docs/results.md). The raw logs behind them:

- Qwen2.5-7B: [`../qwen-zero-shot/results/`](../qwen-zero-shot/results/) (one JSON line per query, with the raw answer)
- RankZephyr-7B: [`../rankzephyr-testbed/rankgpt-repro/results/`](../rankzephyr-testbed/rankgpt-repro/results/) and the
  window caches in [`../rankzephyr-testbed/rankgpt-repro/cache/`](../rankzephyr-testbed/rankgpt-repro/cache/)
