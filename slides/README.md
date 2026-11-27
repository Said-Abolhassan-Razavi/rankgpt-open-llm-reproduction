# The presentation

25-minute talk, IR 2 seminar, 27 November 2026, followed by a 10-minute live demo.

- [`SPEAKER_SCRIPT.md`](SPEAKER_SCRIPT.md): what to say on each slide, word for word.
- `slides.pdf`: the exported deck (added after export).
- [`project/`](project/): the source of the deck, one HTML file per slide (`project/slides/`), the shared style
  (`project/deck.css`) and the slide order (`project/deck.json`). The speaker script is also in each slide’s `<aside>`.

## Outline

| # | Slide | Main sentence |
|:-:|---|---|
| | **Part 1: the paper** | |
| 1 | Title | |
| 2 | The problem | Can a chat LLM re-rank search results with no training? |
| 3 | Spring pipeline vs. RankGPT | The re-ranker is no longer trained, and it orders a list |
| 4 | Three contributions | GPT-4 beats the best trained re-ranker by 2–3 points |
| 5 | Three ways to ask an LLM | Asking for an order beats asking for scores |
| 6 | The method (figure drawn by us) | 20 passages at a time, from the bottom up, 9 calls |
| 7 | Main results (Table 1) | With only a prompt, GPT-4 is best everywhere; GPT-3.5 is not |
| 8 | NovelEval (Table 3) | Even on questions it could not know, GPT-4 ranks best |
| 9 | Distillation (Table 7) | ChatGPT’s rankings are better training data than the usual labels |
| 10 | The paper’s own limits | Does it work with an open model, on a laptop? |
| | **Part 2: our reproduction** | |
| 11 | What we kept and changed | Every change has a reason |
| 12 | The model and the laptop | 200 s → 14 s per window |
| 13 | Our number: NovelEval | 89.2 against GPT-4’s 90.5, but our model learned from GPT |
| 14 | Our testbed row | Better than the spring cross-encoder on all three, significantly |
| 15 | Gains compared with the paper | SciFact: between GPT-3.5 and GPT-4 |
| 16 | Our distillation | Same direction as the paper |
| 17 | Our contribution | What our pair adds |
| 18 | What did not work | Six limits (the talk ends here) |
| 19 | Demo | A win, a failure, and a question from the room |
| 20–25 | Backup | BEIR per dataset, Mr.TyDi and starting order, NovelEval details, output quality, cost, prompting methods |

The talk uses the main reproduction (RankZephyr). The zero-shot baseline with Qwen2.5-7B is in
[`../qwen-zero-shot/`](../qwen-zero-shot/) and is the prepared answer to “is this really zero-shot?”.
