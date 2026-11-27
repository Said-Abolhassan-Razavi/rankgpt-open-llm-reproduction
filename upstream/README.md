# The paper authors’ original code

[`RankGPT-main/`](RankGPT-main/) is the official code of the paper, downloaded from
[github.com/sunnweiwei/RankGPT](https://github.com/sunnweiwei/RankGPT). It is **unchanged**, and it keeps its own
licence ([Apache 2.0](RankGPT-main/LICENSE.txt)).

We use two of its functions directly, without modifying them:

- `create_permutation_instruction` in `rank_gpt.py`: builds the paper’s prompt;
- `receive_permutation` in `rank_gpt.py`: reads the model’s answer into a new order.

[`../qwen-zero-shot/run_noveleval_local.py`](../qwen-zero-shot/run_noveleval_local.py) imports them from here.
`RankGPT-main/NovelEval/` holds the NovelEval test set (21 questions, 20 labelled passages each).

Two things in this folder do not run as shipped; we left them as they are and worked around them:

- `trec_eval.py`, line 67, calls `os.path.exists()` with no argument, and `pytrec_eval` is missing from
  `requirements.txt`;
- `main()` in `rank_gpt.py` uses names that are not defined (`THE_TOPICS`, `data`).
