# RankGPT: Is ChatGPT Good at Search? LLMs as re-ranking agents (Sun et al., EMNLP 2023)

Pair: Zening and Said. Method: zero-shot listwise re-ranking. The LLM reads the query and 20 numbered passages and
writes a permutation (`[2] > [3] > [1]`); a window of 20 with step 10 slides back to front over the BM25 top-50
(ArguAna: top-20, the query's own document removed). GPT-4 is replaced by the open-weights RankZephyr-7B (a Zephyr
fine-tuned on RankGPT permutations) in 4-bit on an 8 GB laptop GPU, with prompts fitted to its 4096-token context.
Every LLM window is cached, so re-runs and the notebook need no GPU. We compare with `ce`, the testbed's cross-encoder,
which re-ranks the same BM25 candidates. `reproduce.ipynb` reproduces Table 3 (NovelEval: RankZephyr reaches the
paper's GPT-4 level on unseen questions) and Table 7 (permutation distillation: a MiniLM-L6 student trained on ChatGPT's
permutations of 10K MS MARCO queries vs on their MS MARCO labels). Research code, caches, logs and all numbers are in the
`rankgpt-repro` repository next to this testbed (`../rankgpt-repro`; its README describes the conda environment).

```
conda activate ir2-rankgpt            # ../rankgpt-repro/requirements.txt: torch (CUDA), transformers, bitsandbytes, ...
python pairs/13-rankgpt/method.py --system rankzephyr      # runs/<dataset>.json; ~3,900 windows, 14 s each on an RTX 4060 (all cached: 3 min, no GPU)
python testbed.py score pairs/13-rankgpt/runs --method "RankGPT (RankZephyr-7B 4-bit, BM25 top-50)" --pair 13-rankgpt --against ce
python pairs/13-rankgpt/demo.py hero                       # the demo queries of demo.md; --interactive for live ones
```

Results (`results.json`: nDCG@10 against `ce` on the same BM25 candidates, paired test over all test queries):

| dataset | queries | RankZephyr-7B | `ce` | delta | 95% CI | p | paper: gpt-3.5 / gpt-4 (BM25 top-100) |
|---|---|---|---|---|---|---|---|
| scifact | 300 | 0.740 | 0.688 | +0.052 | [+0.023, +0.081] | 0.0006 | 0.704 / 0.750 |
| nfcorpus | 323 | 0.361 | 0.347 | +0.014 | [+0.002, +0.026] | 0.026 | 0.356 / 0.385 |
| arguana | 1406 | 0.504 | 0.422 | +0.082 | [+0.062, +0.100] | 7e-17 | not in the paper |

On ArguAna (counter-argument retrieval) RankZephyr is far above `ce` but 1 point below BM25 (not significant, p = 0.09).

AI use: Claude Code wrote most of the code, the notebook and the drafts of these texts under our direction; details in the report.
