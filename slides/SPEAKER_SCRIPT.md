# Speaker script

About one minute per slide; slides 1–18 take about 22–24 minutes. Read it as it is if you forget what to say.

## 1. Title

Hello everyone. We are pair 13, Said and Zening. Our paper is “Is ChatGPT Good at Search?” by Sun and colleagues,
published at EMNLP 2023, where it won an outstanding paper award. The talk has two parts. In part one I explain what
the paper did: the problem, the method and the main results. In part two we show what we reproduced ourselves, on a
laptop and without any paid API, and what we added. We end with what did not work, and then we show a live demo.

## 2. The problem

First, the problem. A search engine works in two steps. First, a fast method like BM25 finds about 100 candidate
passages. Then a re-ranker puts the best ones at the top. The best re-rankers are trained on large labelled
datasets, like MS MARCO, with hundreds of thousands of judged queries. The paper asks a simple question: can a chat
model like ChatGPT or GPT-4 do this re-ranking with only a prompt, and no training at all? And there is a second
worry: if a model looks good, maybe it just remembers the test sets from its training data. The paper addresses
both questions.

## 3. Spring pipeline vs. RankGPT

In the spring course we built the top row. BM25 finds 100 candidates, then a cross-encoder, MiniLM, trained on MS
MARCO, gives each document a score on its own, and we sort by that score. RankGPT keeps the same first step, BM25.
But it replaces the cross-encoder with a chat model like ChatGPT. The chat model is not trained for this. It reads
20 passages at the same time and writes them in order. To cover 100 passages it uses a sliding window, which I
explain in a moment. So two things change: the re-ranker is no longer trained, and it orders a whole list instead of
scoring one document at a time.

## 4. Three contributions

The paper makes three contributions. One: a new way to prompt the model. Instead of asking for a score for each
passage, it asks the model to write the passages in order. Two: a large evaluation of ChatGPT and GPT-4 on standard
benchmarks, TREC and BEIR, on ten languages, and on a new test set called NovelEval. Three: distillation, which
means using ChatGPT’s rankings to train a small and cheap model. The headline result is at the bottom: with only a
prompt, GPT-4 beats the best trained re-ranker by about 2 to 3 points on all three benchmarks.

## 5. Three ways to ask an LLM

There are three ways to ask a language model to rank. The first two give each passage a score. Query generation
asks: how likely is the model to write the query from this passage? Relevance generation asks: is this passage
relevant, yes or no? The third way is the paper’s idea, permutation generation: show 20 passages at once and ask for
their order. The table shows the result on TREC DL19. With the same model, davinci-003, ordering gets 61.5, while the
two scoring methods get about 50 and 45. With the chat models it gets even better: 65.8 for GPT-3.5 and 75.6 for
GPT-4. So asking for an order works better than asking for scores.

## 6. The method

This is the method, in a figure we drew ourselves. On the left is the BM25 list of 100 passages, in blocks of 10.
The model can only read 20 passages at a time. So the paper uses a sliding window. It starts at the bottom, passages
81 to 100, and asks the model to order them. Then it moves up by 10: passages 71 to 90, and so on, until the last
window, passages 1 to 20. That is 9 calls to the model for one query. Because the windows overlap, a good passage
that BM25 put at rank 90 can move up a little in every window and end at the top. On the right is what one window
looks like. Each passage gets a number, and the model answers only with the numbers in order. If the model repeats
or forgets a number, the code removes the repeat and adds the missing passages at the end.

## 7. Main results

This is the paper’s main table. All the systems start from the same 100 passages found by BM25, so the only
difference is the re-ranker. The numbers are nDCG@10: higher is better. The middle rows are models trained on MS
MARCO, like the cross-encoder from our spring course. The last two rows are GPT models that were only given a
prompt, with no training. GPT-4 is the best in every column: for example 75.6 on TREC DL19, against 71.8 for the
best trained model, monoT5 with 3 billion parameters. GPT-3.5 is weaker: it loses to the trained models on TREC. So
the answer to the title is: GPT-4, yes; ChatGPT, not quite. One detail: on BEIR, to save money, GPT-4 only re-ranks
the top 30 from GPT-3.5.

## 8. NovelEval

A fair question is: maybe GPT-4 is good only because it saw these benchmarks during training. To check this, the
authors built a new test set, NovelEval. They wrote 21 questions about events after GPT-4 was released, in June
2023, and collected 20 passages for each from Google, labelled by hand. They checked that the language models could
not answer these questions on their own. The passages are shuffled before re-ranking. The result: GPT-4 scores
90.5, better than every trained model, including monoT5 with 3 billion parameters at 84.6. GPT-3.5 is again weaker,
at 75.7. So even on questions it could not know, GPT-4 ranks best. This is also the table we reproduce first.

## 9. Distillation

The third idea of the paper is distillation. GPT-4 and ChatGPT are expensive to run, so can we teach a small model
to copy them? The authors took 10,000 training queries from MS MARCO and let ChatGPT rank 20 passages for each. That
cost about 40 dollars. Then they trained a small model, DeBERTa-large, to imitate those rankings. Look at the two
DeBERTa rows: trained on the normal MS MARCO labels it gets 42.6 on BEIR; trained on ChatGPT’s rankings it gets
53.0. That is better than ChatGPT itself, the teacher, at 49.4, and even better than monoT5 with 3 billion
parameters. So ChatGPT’s rankings are better training data than the usual labels.

## 10. The paper’s own limits

The authors are honest about four limits. First, everything depends on closed models behind a paid API; the open
models they tried in 2023 were much worse. Second, the method only re-orders what BM25 found; if BM25 misses a
passage, it is lost. Third, it depends on the starting order: if GPT-3.5 starts from a random list instead of the
BM25 list, its score on DL19 falls from 65.8 to 25.2. Fourth, it is expensive, so even the authors used GPT-4 only
on a short list. The first limit gives us our question for part two: does the method still work with an open model,
on a normal laptop?

## 11. What we kept and changed

Now our reproduction. On the left is what we kept from the paper: the same idea, ranking 20 passages and answering
only with their numbers; the same sliding window of 20 with a step of 10, from the bottom of the list to the top;
the same way of reading the answer; and three of the paper’s datasets. On the right is what we had to change. We had
no money for the OpenAI API, so we used an open model, RankZephyr, with 7 billion parameters. To save time we
re-rank the top 50 instead of the top 100. The model can only read 4,096 tokens, so each passage is cut to about 110
words instead of 300. And we use the class testbed’s BM25, so our numbers can be compared with the rest of the
class. Every change is written down, and each one has a reason.

## 12. The model and the laptop

Why did we choose RankZephyr? It is free and open, it runs on a laptop, and it was trained on rankings made by
GPT-3.5 and GPT-4, so it is the closest open replacement for GPT-4. Compressed to 4 bits, it fits in 8 gigabytes of
GPU memory. We had two technical problems. First, the model can only read 4,096 tokens; longer prompts gave nonsense
answers, so we had to shorten the passages. Second, on our laptop a long prompt did not fit in GPU memory, and one
window took more than three minutes. We fixed this by reading the prompt in smaller pieces: now one window takes
about 14 seconds. And almost every answer, more than 99.6 percent, is a valid ranking.

## 13. Our number: NovelEval

Here is the first number we produced ourselves. We ran the same 21 NovelEval questions, with the passages shuffled
as in the paper, three times with different shuffles. Our model, RankZephyr with 7 billion parameters, gets 89.2
nDCG@10 on average. GPT-4 in the paper gets 90.5, and GPT-3.5 gets 75.7. Our BM25 gives 55.4, almost the same as
the paper’s 55.8, which tells us our data and scoring are right. But I want to be honest about one thing: RankZephyr
was trained on rankings made by GPT-3.5 and GPT-4. So this shows that GPT-4’s skill can be copied into a small
model. It does not show that any small model can do this without training.

## 14. Our testbed row

This is our row in the class table. The testbed has three datasets, and we used all their test queries, with the
same scoring script as everyone in the class. We compare with the cross-encoder from the spring course, because
that is exactly the part our method replaces. RankZephyr is better on all three datasets: plus 5.2 points on
SciFact, plus 1.4 on NFCorpus and plus 8.2 on ArguAna. The p-values are all below 0.05, and the 95 percent
intervals do not include zero, so these are real differences, not noise. One thing to notice: on ArguAna, plain
BM25, at 51.6, is still a bit better than our model. I come back to that at the end.

## 15. Gains compared with the paper

Can we compare our numbers with the paper’s? Not directly, because our BM25 is a different program from theirs. So
we compare the gain: how much each re-ranker adds on top of its own BM25. On SciFact our model adds 6.4 points. The
paper’s GPT-3.5 adds 2.5 and GPT-4 adds 7.1, so we are in between. On NFCorpus we add 4.0, a little less than
GPT-3.5 with 4.9. ArguAna is not in the paper. So the reproduction works: an open model on a laptop gives gains of
the same size as the paper’s GPT models.

## 16. Our distillation

We also redid the paper’s distillation, at a small scale. The authors published ChatGPT’s rankings for their 10,000
training queries. We used them to train a very small model, MiniLM with 22 million parameters. We also trained the
same model on the normal MS MARCO labels for the same queries. The result goes in the same direction as the paper:
trained on ChatGPT’s rankings, the student works, for example 64.5 on SciFact; trained on the labels, it collapses
to 21.6. But our student is about 20 times smaller than the paper’s, and it stays a little below the cross-encoder.
Our guess for why the labels fail: one relevant passage per query is a weak signal, while a full ranking of 20
passages gives much more information. That is a hypothesis; we did not test it.

## 17. Our contribution

To sum up what we add beyond the paper. Top row: we ran the method without any paid API, on a laptop, in about 13
hours. We tested it on the class testbed, with all queries, against the cross-encoder from the spring course, with
significance tests. And we added a dataset the paper did not use, ArguAna. Bottom row: we measured how much of each
passage the model really reads, about 60 percent. We saved every answer of the model, so anyone can check our
numbers without a GPU. And we compared eight prompting methods with a small model. Now, what did not work.

## 18. What did not work

Finally, what did not work, and the limits of our reproduction. One, the most important: our model was trained on
GPT’s rankings. So our result supports the paper’s distillation idea more than its main claim, that a model with no
training can do this. Two: the model can only read 4,096 tokens, so it sees only about 60 percent of each abstract;
one of our demo queries fails exactly because of this. Three: we re-ranked the top 50, not the top 100, and we did
not measure what that costs. Four: on ArguAna our model beats the cross-encoder but not plain BM25. Five: it is slow,
about 13 hours on a laptop, where the cross-encoder needs minutes. Six: we cannot be sure the model never saw the
test data. Thank you. Now we show the demo.

## 19. Demo

We prepared three queries. The first is a win: a SciFact claim where the right abstract contradicts the claim
without using the same words. BM25 and the cross-encoder put it at rank 10; our model moves it to rank 1. The second
is a failure: the evidence sentence is at word 128, but the model only saw the first 122 words, so it missed it.
The third is yours: give us a question, and we run it live. If nobody has one, we use “crib death”: the model knows
this means sudden infant death syndrome, while word matching finds nothing.

*How:* run `demo.py` with `hero`, `fail` or `wild`; the interactive mode takes a question from the room. Load the
model before the session. If anything fails, play the 2-minute recording.

## If someone asks “is this really zero-shot?”

Good question. RankZephyr was trained on GPT’s rankings, so it is not. That is why we also ran a general model,
Qwen2.5-7B, which was never trained for ranking, with the paper’s exact prompt. On NovelEval it gets 79.7 nDCG@10,
close to GPT-3.5’s 75.7. But only 30 percent of its answers were valid rankings, against more than 99 percent for
RankZephyr. So the method works zero-shot, and training on GPT’s rankings adds about 10 points and fixes the format.
