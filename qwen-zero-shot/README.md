# Zero-shot baseline: Qwen2.5-7B with the paper’s exact prompt

**Author:** Said Abolhassan Razavi. **Status:** complete, NovelEval only.

## Why this experiment exists

The paper claims that a chat model can re-rank search results **with only a prompt, without any training for
ranking**. Our main model, RankZephyr, cannot test that claim, because it was trained on GPT’s rankings. So we also
ran a **general chat model that was never trained for ranking**, Qwen2.5-7B-Instruct, with the paper’s code left
as it is:

- the prompt is built by the authors’ own `create_permutation_instruction` from
  [`upstream/RankGPT-main/rank_gpt.py`](../upstream/RankGPT-main/rank_gpt.py), unchanged;
- the answer is read by the authors’ own `receive_permutation`, unchanged;
- only the model call is replaced: the local Ollama server instead of OpenAI.

## Result

NovelEval, 21 questions, 20 passages each, randomly shuffled before re-ranking (as in the paper), 5 seeds:

| | nDCG@1 | nDCG@5 | nDCG@10 |
|---|:-:|:-:|:-:|
| Shuffled order, before re-ranking | 33.81 ± 6.16 | 31.81 ± 3.35 | 41.57 ± 1.71 |
| **Re-ranked by Qwen2.5-7B** | **81.43 ± 1.99** | **76.92 ± 2.61** | **79.67 ± 2.80** |
| gpt-3.5-turbo (paper) | 76.19 | 74.15 | 75.71 |
| gpt-4 (paper) | 85.71 | 87.49 | 90.45 |
| RankZephyr-7B (our main reproduction) | 87.30 ± 2.97 | 87.09 ± 1.74 | 89.17 ± 0.78 |

**What this shows:**

- A free 7B model with no ranking training reaches about the level of GPT-3.5 on the paper’s own test.
- But only **32 of 105 answers were complete, valid rankings**. The others repeated ids, left some out, or stopped
  early; the paper’s parser repaired them silently. RankZephyr, trained on GPT’s rankings, follows the format in
  more than 99% of windows.
- So the method works zero-shot, but **training on GPT’s rankings adds about 10 points and fixes the format**.

**Limits:** 21 questions only; NovelEval has 20 passages per query, so the sliding window runs a single window; and
the model is newer than NovelEval, so it may know some answers (see the closed-book check in `NOTES.md`).

## Files

| File | What it is |
|---|---|
| [`run_noveleval_local.py`](run_noveleval_local.py) | Re-ranks NovelEval with the local model; logs every raw answer, token counts and timings |
| [`closed_book_noveleval.py`](closed_book_noveleval.py) | Asks the model the 21 questions with no passages (contamination check) |
| [`results/`](results/) | One log per run (see below) |
| [`NOTES.md`](NOTES.md) | Lab notes: setup, every number, timing and problem, in order |
| [`requirements.txt`](requirements.txt) | Python packages |

### The logs

| File | Run |
|---|---|
| `noveleval_qwen2.5-7b_shuffle-seed{0..4}_start0_n21.jsonl` | **The reported result**: 21 queries, shuffled with seeds 0–4 |
| `noveleval_qwen2.5-7b_start0_n21.jsonl` | First run, on the stored order of `data.json`. **Not comparable with the paper**: that order is already sorted by relevance (65.0 before re-ranking). Kept as a documented mistake |
| `noveleval_qwen2.5-7b_start0_n1.jsonl` | The one-query test |
| `noveleval_closedbook_qwen2.5-7b.jsonl` | The closed-book check |

Each line of a re-ranking log holds: the query, the exact shuffle used (`initial_order`), the raw model answer, the
parsed ranking, the format errors, nDCG@1/5/10 before and after, the real prompt token count, prompt-reading and
generation time, and whether the laptop was plugged in.

## How to run

Tested on Windows 11 with an RTX 5060 laptop GPU (8 GB) and Python 3.12.

1. Install [Ollama](https://ollama.com) and download the model (about 4.7 GB):
   ```
   ollama pull qwen2.5:7b
   ```
2. Install the Python packages:
   ```
   pip install -r requirements.txt
   ```
3. From this folder:
   ```
   python run_noveleval_local.py                               # one query, to check that everything works
   python run_noveleval_local.py --limit 21 --shuffle-seed 0   # all 21 queries, shuffled with seed 0
   python closed_book_noveleval.py                             # the closed-book check
   ```

The script sets the context to 8,192 tokens (Ollama’s default of 4,096 would silently cut the prompt) and refuses
to overwrite an existing log unless `--overwrite` is given. One call takes about 7 seconds when plugged in, so
21 queries take about 2.5 minutes.
