# The paper in plain words

**Sun et al., “Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents”, EMNLP 2023.**
All numbers below were copied from the arXiv version (v3) of the paper and checked digit by digit.

## The problem

Search engines work in two steps. A fast method such as BM25 finds about 100 candidate passages, then a
**re-ranker** puts the best ones on top. Good re-rankers are trained on large labelled datasets such as MS MARCO.

The paper asks two questions:

1. Can a chat model like ChatGPT or GPT-4 do the re-ranking **with only a prompt and no training**?
2. If it looks good, is that real, or did the model simply **memorise the test sets** during its training?

## The three contributions

1. **Permutation generation.** Instead of scoring each passage, the model reads 20 numbered passages and writes
   their order (`[3] > [1] > [12] > …`). A **sliding window** of 20 passages, moving from the bottom of the list
   to the top in steps of 10, re-ranks 100 passages in 9 calls.
2. **A large evaluation** of ChatGPT and GPT-4: TREC DL19 and DL20, eight BEIR datasets, Mr.TyDi in ten
   languages, and **NovelEval**, a new test set built so that the models cannot have memorised it.
3. **Permutation distillation:** ChatGPT’s rankings are used as training data for a small, cheap re-ranker.

## How the sliding window works

```
BM25 ranks:  1-10 | 11-20 | 21-30 | ... | 71-80 | 81-90 | 91-100
window 1:                                          [ 81 ........ 100 ]
window 2:                                  [ 71 ........ 90 ]
...                                       (moves up by 10 each time)
window 9:    [ 1 ........ 20 ]
```

Because consecutive windows overlap by 10, a relevant passage that BM25 put at rank 90 can move up a little in
every window and end at the top. If the model repeats or forgets an id, the parser drops the repeat and appends
the missing passages in their old order.

## Three ways to ask an LLM to rank (Table 4, TREC DL19, nDCG@10)

| Model | Relevance generation (“is it relevant?”) | Query generation (“could it produce the query?”) | Permutation generation (ordering) |
|---|:-:|:-:|:-:|
| text-curie-001 (about 6.7B) | 41.53 | 49.76 | 54.21 |
| text-davinci-003 (about 175B) | 50.58 | 45.37 | 61.50 |
| gpt-3.5-turbo | not tested | not tested | 65.80 |
| gpt-4 | not tested | not tested | 75.59 |

Asking for an order works better than asking for scores. The chat models were only tested with ordering.

## Main results (Table 1, nDCG@10, all systems re-rank the same BM25 top 100)

| Re-ranker | Training | DL19 | DL20 | BEIR avg |
|---|---|:-:|:-:|:-:|
| BM25 alone | none | 50.58 | 47.96 | 43.42 |
| monoBERT (340M) | MS MARCO | 70.50 | 67.28 | 47.16 |
| monoT5 (220M) | MS MARCO | 71.48 | 66.99 | 49.07 |
| monoT5 (3B) | MS MARCO | 71.83 | 68.89 | 51.36 |
| Cohere Rerank-v2 | commercial | 73.22 | 67.08 | 49.45 |
| gpt-3.5-turbo | prompt only | 65.80 | 62.91 | 49.37 |
| **gpt-4** † | prompt only | **75.59** | **70.56** | **53.68** |

† On BEIR, GPT-4 re-ranks only GPT-3.5’s top 30, to cut the cost to about a fifth.

**BEIR, dataset by dataset (Table 1):**

| | Covid | NFCorpus | Touche | DBPedia | SciFact | Signal | News | Robust04 | Avg |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| BM25 | 59.47 | 30.75 | 44.22 | 31.80 | 67.89 | 33.05 | 39.52 | 40.70 | 43.42 |
| monoT5 (3B) | 80.71 | 38.97 | 32.41 | 44.45 | 76.57 | 32.55 | 48.49 | 56.71 | 51.36 |
| gpt-3.5-turbo | 76.67 | 35.62 | 36.18 | 44.47 | 70.43 | 32.12 | 48.85 | 50.62 | 49.37 |
| gpt-4 † | 85.51 | 38.47 | 38.57 | 47.12 | 74.95 | 34.40 | 52.89 | 57.55 | 53.68 |

GPT-4 is best on 5 of the 8 datasets. monoT5-3B wins SciFact and NFCorpus, and plain BM25 wins Touche
(argument retrieval).

## NovelEval (Table 3)

21 questions from four domains, written after GPT-4’s release (June 2023). For each, 20 passages from Google
search were labelled by hand (0 = not relevant, 1 = partly relevant, 2 = relevant) and shuffled before
re-ranking. The tested LLMs could not answer any of the questions without the passages.

| System | nDCG@1 | nDCG@5 | nDCG@10 |
|---|:-:|:-:|:-:|
| BM25 | 33.33 | 45.96 | 55.77 |
| monoBERT (340M) | 78.57 | 70.65 | 77.27 |
| monoT5 (220M) | 83.33 | 77.46 | 81.27 |
| monoT5 (3B) | 83.33 | 78.38 | 84.62 |
| gpt-3.5-turbo | 76.19 | 74.15 | 75.71 |
| **gpt-4** | **85.71** | **87.49** | **90.45** |

## Other languages (Table 2, Mr.TyDi, average nDCG@10 over 10 languages, first 100 queries each)

| BM25 | mmarcoCE (trained multilingual cross-encoder) | gpt-3.5-turbo | gpt-4 |
|:-:|:-:|:-:|:-:|
| 38.10 | 60.28 | 55.96 | 62.93 |

GPT-4 still trails the trained model in Bengali, Telugu and Thai.

## The starting order matters (Table 5, TREC DL19, gpt-3.5-turbo)

| Starting list | nDCG@10 |
|---|:-:|
| BM25 order | 65.80 |
| Random order | 25.17 |
| Reverse order | 32.77 |
| BM25 order, re-ranked twice | 66.62 |

## Distillation (Table 7, nDCG@10)

10,000 MS MARCO training queries, 20 BM25 passages each, ranked by ChatGPT (about $40 of API calls), RankNet loss.

| Trained on | Model | DL19 | DL20 | BEIR avg |
|---|---|:-:|:-:|:-:|
| nothing | BM25 | 50.58 | 47.96 | 43.42 |
| nothing | ChatGPT (the teacher) | 65.80 | 62.91 | 49.37 |
| MS MARCO labels | monoT5 (3B) | 71.83 | 68.89 | 51.36 |
| MS MARCO labels | DeBERTa-large | 68.89 | 61.38 | 42.64 |
| MS MARCO labels | LLaMA-7B | 69.24 | 58.97 | 47.71 |
| **ChatGPT’s rankings** | **DeBERTa-large** | 70.66 | 67.15 | **53.03** |
| ChatGPT’s rankings | LLaMA-7B | 71.78 | 66.89 | 51.68 |

The small student trained on ChatGPT’s rankings beats its teacher and the 3B monoT5 on BEIR.
(The paper names the student inconsistently: DeBERTa-large, DeBERTa-v3-large and DeBERTa-v3-base, 435M or 440M.)

## The authors’ own limitations

- The results rely on closed models behind a paid API; open models lagged behind in 2023.
- Only the second stage is studied: what BM25 misses can never be found.
- The method is sensitive to the starting order (table above).
- It is expensive: GPT-4 is used on BEIR only over a short list.
