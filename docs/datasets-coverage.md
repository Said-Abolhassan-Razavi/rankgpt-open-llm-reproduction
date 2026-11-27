# Which datasets the paper used, and which we used

## What the paper tested with ChatGPT and GPT-4

| Experiment | Datasets | Models |
|---|---|---|
| Main results (Table 1) | TREC DL19, DL20; BEIR: Covid, NFCorpus, Touche, DBPedia, SciFact, Signal, News, Robust04 | gpt-3.5-turbo, gpt-4 |
| Other languages (Table 2) | Mr.TyDi, 10 languages, first 100 queries each | gpt-3.5-turbo, gpt-4 |
| New questions (Table 3) | NovelEval, 21 questions | gpt-3.5-turbo, gpt-4 |
| Ways to ask (Table 4) | TREC DL19, DL20 | text-curie-001, text-davinci-003, gpt-3.5-turbo, gpt-4 |
| Starting order, repeated passes (Table 5) | TREC DL19 | gpt-3.5-turbo, gpt-4 |
| Other LLMs (Table 6) | TREC DL19, top 20 only | Claude, Bard, Flan-T5, ChatGLM-6B, Vicuna-13B and others |
| Distillation (Table 7) | Trained on 10K MS MARCO queries; tested on DL19, DL20, BEIR | DeBERTa-large, LLaMA-7B students |

## What we tested

| Experiment | Model | Datasets |
|---|---|---|
| Main reproduction | RankZephyr-7B | NovelEval; SciFact (300 queries, top 50); NFCorpus (323, top 50); ArguAna (1,406, top 20) |
| Distillation | MiniLM-L6 student on the paper’s ChatGPT rankings | SciFact, NFCorpus, ArguAna, NovelEval |
| Prompting methods | Flan-T5-large, 8 methods | SciFact, first 100 queries |
| Zero-shot baseline | Qwen2.5-7B with the paper’s prompt | NovelEval (5 shuffles), plus a closed-book check |

## Overlap

| Dataset | In the paper | In the class testbed | In our runs |
|---|:-:|:-:|:-:|
| NovelEval | ✓ | | ✓ (both models) |
| SciFact | ✓ | ✓ | ✓ (through the testbed) |
| NFCorpus | ✓ | ✓ | ✓ (through the testbed) |
| ArguAna | | ✓ | ✓ (through the testbed) |
| TREC DL19, DL20 | ✓ | | |
| Covid, Touche, DBPedia, Signal, News, Robust04 | ✓ | | |
| Mr.TyDi | ✓ | | |

SciFact and NFCorpus are in both the paper and the class testbed, so one run serves both comparisons: directly with
the class (same data, same scorer), and with the paper through the gain over BM25.

**Not covered:** TREC DL19 and DL20, the paper’s headline benchmark. It needs Java and Pyserini and a separate
pipeline; we chose the testbed datasets so that our results can be compared with the rest of the class.

None of us used ChatGPT or GPT-4. Every comparison with them uses the paper’s published numbers.
