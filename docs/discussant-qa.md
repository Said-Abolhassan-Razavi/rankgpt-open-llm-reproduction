# Short answers to the questions we expect

Each answer fits in about a minute.

## For the auditor (are the code and numbers right?)

**Is this really RankGPT, or a copy of GPT-4?**
It is the paper’s method (permutation generation with a sliding window of 20, step 10) with an open model.
RankZephyr was trained on GPT-3.5 and GPT-4 rankings, so it is a distilled RankGPT; we say so on the slides. To test
the paper’s zero-shot claim we also ran a general model, Qwen2.5-7B, with the paper’s exact prompt: 79.7 nDCG@10 on
NovelEval, close to GPT-3.5’s 75.7.

**Are the baselines fair?**
Yes. On the testbed every system re-ranks the same BM25 candidates and is scored by the same shared script on all
test queries. We compare with the spring cross-encoder, the component our method replaces, using a paired t-test
and a bootstrap 95% confidence interval.

**Why top 50 and not top 100?**
To halve the cost on a laptop: 4 windows per query instead of 9. Passages at ranks 51–100 cannot move up. We have
not measured the effect, and we list it as a limitation.

**The passages are shorter than in the paper. Does that matter?**
RankZephyr cannot read more than 4,096 tokens, so passages are cut to about 110 words; it reads about 60% of each
SciFact abstract. It still beats the cross-encoder, which reads everything, but one of our failure cases comes
exactly from the cut.

**Can we check your numbers?**
Yes. Every model answer is saved (one JSON line per window), so every table can be rebuilt without a GPU. Our BM25
on NovelEval (55.4) matches the paper’s (55.8), and the testbed baselines match the official table.

**Do the results hold up?**
On the testbed, with all queries and significance tests, yes. On NovelEval the test has only 21 questions, so small
differences are noise; we report the spread over several shuffles. A quick test on 50 NFCorpus queries pointed the
wrong way, which is why we only report full runs.

## For the skeptic (is it useful in practice?)

**What does it cost?**
About 13.5 seconds per window on a laptop GPU, so about 13 hours for the three testbed datasets. The cross-encoder
does the same job in minutes. In the paper, ranking 10,000 queries with GPT-3.5 cost about $40, and GPT-4 was used
only on short lists to save money.

**Is it worth it?**
It depends on the data. On SciFact it gains 5 points over the cross-encoder; on NFCorpus only 1.4. On ArguAna it
does not beat plain BM25. A cheaper path is the paper’s distillation idea: train a small re-ranker on the LLM’s
rankings once, then use the small model.

**How does it link to other papers in the seminar?**
It replaces the trained re-ranker of the classic two-stage pipeline (BM25, then a cross-encoder) by a prompted LLM.
It only re-orders what the first stage found, so it combines with any better first-stage retriever, for example the
dense or late-interaction retrievers studied by other pairs.

**Does it work without OpenAI?**
Yes, that is the main thing we showed: open 7B models on an 8 GB laptop give gains of the same size as the paper’s
GPT models, as long as the model follows the output format.
