# How to reproduce our results, step by step

Three levels, from cheapest to most complete. Levels 1 and 2 need no GPU.

## Level 1: check the numbers from the saved logs (1 minute, no GPU)

Every model answer of both experiments is saved in this repository.

```
git clone https://github.com/Said-Abolhassan-Razavi/rankgpt-open-llm-reproduction.git
cd rankgpt-open-llm-reproduction
python scripts/summarize_qwen.py --check
```

This rebuilds the Qwen2.5-7B NovelEval tables and fails if they differ from [`results.md`](results.md). It needs
only Python 3.10+, no extra package. The same check runs on GitHub after every push.

## Level 2: rebuild the RankZephyr tables from its cache (minutes, no GPU)

```
cd rankzephyr-testbed/rankgpt-repro
pip install -r requirements.txt
python scripts/07_report.py                    # rebuilds results/summary.md from the result files
python scripts/10_truncation_analysis.py       # how much of each passage the model read
python scripts/04_run_noveleval.py --tag rankzephyr --seeds 0 1 2 --orders shuffled bm25 released
```

The last command replays NovelEval from the saved windows; it downloads only RankZephyr’s tokenizer (a few MB).
For the class testbed table, see [`../demo/README.md`](../demo/README.md) for how to place the submission folder in
the testbed, then run `pairs/13-rankgpt/method.py` (about 3 minutes from the cache) and `testbed.py score`.

## Level 3: run the models yourself (a GPU with about 6 GB free)

### Zero-shot baseline, Qwen2.5-7B (about 15 minutes)

1. Install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b` (4.7 GB).
2. `pip install -r qwen-zero-shot/requirements.txt`
3. From `qwen-zero-shot/`:
   ```
   python run_noveleval_local.py                               # one query: check that everything works
   python run_noveleval_local.py --limit 21 --shuffle-seed 0   # repeat for seeds 0 to 4
   ```
   Existing logs are never overwritten; move them away or add `--overwrite` to run again.

### Main reproduction, RankZephyr-7B (about 13 hours for the three testbed datasets)

Follow [`../rankzephyr-testbed/rankgpt-repro/README.md`](../rankzephyr-testbed/rankgpt-repro/README.md). The model
(14 GB) is downloaded from Hugging Face on first use and loaded in 4-bit. Each window is cached as it is computed,
so a run can be stopped and resumed.

## Things that will trip you up

- **Ollama’s default context is 4,096 tokens** and silently cuts longer prompts; our script sets 8,192.
- **Run on mains power.** On battery the laptop GPU was about a third slower.
- **NovelEval’s stored passage order is already sorted by relevance.** Always shuffle (`--shuffle-seed`), as the paper does.
- **The authors’ `trec_eval.py` crashes as shipped**; score with `pytrec_eval` or the class testbed.
- **On Windows, Smart App Control may block a freshly installed library once** (we saw it with SciPy); import-test a
  new environment before relying on it.
