# Glossary

Short definitions of the terms used in this repository.

| Term | Meaning |
|---|---|
| **BM25** | A classic search formula that scores a document by how often it contains the query’s words, with corrections for word rarity and document length. Fast; the first stage of search. |
| **First stage / second stage** | Search in two steps: a fast method (BM25) finds about 100 candidates, then a slower, better **re-ranker** orders them. |
| **Re-ranker** | A model that re-orders the candidates found by the first stage. |
| **Cross-encoder** | A trained re-ranker that reads the query and one document together and outputs a relevance score. The spring course used MiniLM-L6 trained on MS MARCO; the class testbed calls it `ce`. |
| **Pointwise / listwise** | Pointwise: score each document on its own (cross-encoder). Listwise: look at a list of documents together and output their order (RankGPT). |
| **Permutation generation** | The paper’s prompt: give the LLM 20 numbered passages and ask for their order, e.g. `[3] > [1] > [12]`. |
| **Relevance generation / query generation** | Two older ways to use an LLM as a pointwise scorer: “is this passage relevant? yes/no”, or “how likely is the query given this passage?”. |
| **Sliding window** | Re-ranking 100 passages 20 at a time, from the bottom of the list to the top, moving by 10 each time (9 calls per query). |
| **Zero-shot** | Used for a task without any training for that task; only a prompt. |
| **Distillation** | Training a small model to imitate a large one, here on ChatGPT’s rankings. |
| **RankZephyr** | An open 7B model fine-tuned on rankings produced by RankGPT with GPT-3.5 and GPT-4: a distilled RankGPT. |
| **Qwen2.5-7B-Instruct** | A general open 7B chat model, never trained for ranking. Our zero-shot baseline. |
| **4-bit quantisation** | Storing the model’s weights in 4 bits instead of 16, so a 7B model fits in about 5 GB of GPU memory. |
| **Context window** | The maximum length of text (in tokens) a model can read at once: 4,096 for RankZephyr, 8,192 as we set it for Qwen. |
| **Token** | A piece of a word; about three quarters of an English word on average. |
| **nDCG@10** | The main score: how good the top 10 results are, giving more weight to relevant documents ranked higher. 0 to 100 here; higher is better. nDCG@1 and @5 look at the top 1 and 5. |
| **Recall@100** | The share of all relevant documents found in the top 100. A re-ranker of the top 50 cannot change it. |
| **Paired t-test, p-value** | Compares two systems query by query. A small p (below 0.05) means the difference is unlikely to be chance. |
| **Bootstrap 95% CI** | A range for the true difference, estimated by resampling the queries; if it excludes zero, the difference is reliable. |
| **Shuffle seed** | The number that fixes a random order, so a shuffled run can be repeated exactly. |
| **BEIR** | A collection of retrieval test sets from different domains (SciFact, NFCorpus, ArguAna, …). |
| **TREC DL19 / DL20** | Web-search test sets built on MS MARCO passages; the paper’s headline benchmark. |
| **MS MARCO** | A large set of real search queries with labelled answers, used to train most re-rankers. |
| **NovelEval** | The paper’s own test set: 21 questions about events after GPT-4’s release, 20 labelled passages each. |
| **Mr.TyDi** | A multilingual retrieval test set (10 languages in the paper). |
| **Class testbed** | The seminar’s shared setup (SciFact, NFCorpus, ArguAna, one BM25, one scorer), so that every pair’s method is comparable. |
| **Ollama** | A program that runs open LLMs locally and serves them over a local web address. |
