# Changelog

## 2026-11-27: documented release

- Repository restructured: `qwen-zero-shot/` (zero-shot baseline), `rankzephyr-testbed/` (main reproduction),
  `upstream/` (the authors’ code, unchanged), `docs/`, `results/`, `demo/`, `slides/`, `scripts/`, `data/`,
  `assets/figures/`.
- Documentation: paper summary with its tables, setup and deviations, all results, dataset coverage, limitations,
  prepared answers, glossary, step-by-step reproduction guide, timeline.
- `results/summary.csv`: every headline number in one machine-readable table.
- `scripts/summarize_qwen.py` and a GitHub Actions check that the logs still give the reported numbers.
- Figures: sliding window, NovelEval results, class-testbed results (light and dark mode).
- Apache 2.0 licence and `CITATION.cff`.

## 2026-11-14: first version

- Qwen2.5-7B NovelEval runs (stored order, then 5 shuffle seeds), closed-book check, lab notes.
