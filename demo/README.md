# Live demo

Three prepared queries show where the method wins, where it fails, and how it handles a question from the audience.
Each prints BM25, the spring cross-encoder and RankZephyr side by side. The prepared ones run from the saved model
answers, in seconds, **without a GPU**.

| | Query | nDCG@10: BM25 · cross-encoder · RankZephyr | Why |
|---|---|:-:|---|
| **Hero** | SciFact 1278: “The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events.” | 28.9 · 28.9 · **100** | The relevant abstract contradicts the claim without using its words; RankZephyr moves it from rank 10 to rank 1. |
| **Failure** | SciFact 569: “In adult tissue, most T cells are memory T cells.” | 100 · 100 · **0** | The supporting sentence starts at word 128 of the abstract; the passage was cut at 122 words to fit RankZephyr’s 4,096-token context, so the model never saw it. |
| **Wildcard backup** | NFCorpus PLAIN-977: “crib death” | 0 · 0 · **46.9** | The model knows that crib death is sudden infant death syndrome; word matching finds nothing. |

## How to run

The demo script belongs to the class-testbed submission. Copy
[`../rankzephyr-testbed/pair13-submission/`](../rankzephyr-testbed/pair13-submission/) into a clone of
[the class testbed](https://github.com/kimgerdes/ir2-testbed) as `pairs/13-rankgpt/`, then from the testbed root:

```
python pairs/13-rankgpt/demo.py hero
python pairs/13-rankgpt/demo.py fail
python pairs/13-rankgpt/demo.py wild
python pairs/13-rankgpt/demo.py --query "a question from the room"     # one live query
python pairs/13-rankgpt/demo.py --interactive                           # several live queries, empty line to stop
```

A live query runs BM25 and the cross-encoder over the corpus, then one RankZephyr window on the BM25 top 20 (about
15 seconds per window once the model is loaded, on an 8 GB GPU). `--dataset` picks scifact, nfcorpus or arguana.
Load the model before the session starts.

**Fallback:** if anything fails during the talk, play the 2-minute screen recording (link in
[`../rankzephyr-testbed/pair13-submission/demo.md`](../rankzephyr-testbed/pair13-submission/demo.md)).
