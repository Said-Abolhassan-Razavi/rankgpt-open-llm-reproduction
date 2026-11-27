# Scripts

Small tools that work on the saved results, with no model and no GPU.

| Script | What it does |
|---|---|
| [`summarize_qwen.py`](summarize_qwen.py) | Rebuilds the Qwen2.5-7B NovelEval tables (per seed, mean ± sd, format errors) from `qwen-zero-shot/results/`. With `--check`, fails if the logs do not give the numbers reported in `docs/results.md`. Standard library only. |

```
python scripts/summarize_qwen.py --check
```

The main reproduction has its own numbered scripts in
[`../rankzephyr-testbed/rankgpt-repro/scripts/`](../rankzephyr-testbed/rankgpt-repro/scripts/); for example
`07_report.py` rebuilds its summary from the result files, also without a GPU.
