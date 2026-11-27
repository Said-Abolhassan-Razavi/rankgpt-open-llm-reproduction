# rankgpt-repro

Reproduction of **RankGPT**: Sun et al., *Is ChatGPT Good at Search? Investigating Large Language Models as
Re-Ranking Agents* (EMNLP 2023, arXiv 2304.09542), with open models only (no API):

| part | what | models |
|---|---|---|
| R1 | NovelEval (Table 3): 21 questions × 20 passages, shuffled input (3 seeds) | RankZephyr-7B (4-bit), BM25, MiniLM cross-encoder, distilled students |
| R2 | Permutation distillation (Table 7, small scale): RankNet on the released ChatGPT permutations of 10K MS MARCO queries vs. MS MARCO labels | MiniLM-L6-H384 student |
| R3 | BEIR scifact / nfcorpus / arguana, BM25 top-50 re-ranking with sliding windows (w=20, s=10) + paired tests | RankZephyr-7B, cross-encoder, students |
| R4 | SciFact: pointwise / pairwise / listwise / setwise prompting cost–quality front (revisits Table 4) | Flan-T5-large via `llm-rankers` |

See `../REPORT.md` for the write-up (results, setup, status), `results/summary.md` for every number, and
`../COLAB_PLAN.md` with `../RankGPT_Colab_Runbook.ipynb` for the optional Colab experiments.

## Layout
```
data/raw/        beir/{scifact,nfcorpus}  noveleval/                 (inputs; in this package only what the Colab runs need)
data/processed/  <set>/candidates.jsonl                              testbed BM25 top-100 with 200-word texts
src/rankrepro/   common.py data.py bm25.py evaluate.py crossencoder.py llm_backend.py listwise.py distill.py testbed_io.py
scripts/         01_prepare_data.py 01b_candidates_from_testbed.py 02_run_crossencoder.py 03_run_listwise.py
                 04_run_noveleval.py 05_distill.py 06_setwise_scifact.py 07_report.py 08_testbed_score.py 09_demo.py
                 10_truncation_analysis.py 11_compare_runs.py 12_check_generation.py merge_caches.py
                 overnight_r4.sh overnight_r3.sh finalize_submission.sh keep_awake.py
third_party/     llm-rankers (vendored, Apache-2.0)
notebooks/       make_colab_notebook.py (the Colab runbook), make_reproduce_notebook.py (the submission's reproduce.ipynb)
results/         json + window logs + summary.md       cache/listwise/  per-window LLM outputs
runs/            TREC run files (rebuilt from the caches; the package has only runs/noveleval, needed by the R1 replay)
hf_cache/        HF_HOME for the models (created on first use)
```

## Environment
Python 3.11 with the packages of `requirements.txt` (torch with CUDA, transformers, bitsandbytes, bm25s,
pytrec_eval, ...). On the laptop we used a conda env `ir2-rankgpt` on Windows with an RTX 4060 (8 GB). Models are cached
in `hf_cache/` unless `HF_HOME` is set.

## Run order
```bash
python scripts/01_prepare_data.py                                   # bm25s runs (cross-check) + NovelEval BM25
python scripts/01b_candidates_from_testbed.py                       # candidates from the course testbed's BM25 (../ir2-testbed)
python scripts/02_run_crossencoder.py --hits 50 100 --noveleval     # cross-encoder controls
python scripts/04_run_noveleval.py --tag rankzephyr                 # R1
python scripts/05_distill.py --teacher chatgpt                      # R2 (a)
python scripts/05_distill.py --teacher marco --label_mode binary    # R2 (b)
python scripts/03_run_listwise.py --set scifact --hits 50 --tag rankzephyr          # R3, one set (ArguAna: --hits 20)
python scripts/06_setwise_scifact.py --limit 100                    # R4
python scripts/08_testbed_score.py --tag rankzephyr_w20s10 --hits 50 --arguana_hits 20 --method "..."   # shared testbed scorer
python scripts/07_report.py                                         # results/summary.md
python scripts/10_truncation_analysis.py                            # how much of each passage the 4096-token prompts kept (no GPU)
python scripts/11_compare_runs.py --set scifact --runs <run> <run>  # paired differences between runs (no GPU)
python scripts/12_check_generation.py --set scifact --run <new run> --ref rankzephyr_w20s10_top50   # same answers as a reference run?
python scripts/09_demo.py --worst                                   # demo candidates: largest gain over both baselines, largest loss
bash scripts/overnight_r4.sh                                        # R4 as two parallel Flan-T5 processes (laptop paths)
bash scripts/overnight_r3.sh                                        # R3 full runs, shared scoring, summary (laptop paths)
bash scripts/finalize_submission.sh                                 # rebuild ../ir2-testbed/pairs/13-rankgpt from the caches (laptop paths)
```
Every LLM window is cached in `cache/listwise/<tag>_<set>.jsonl`; re-running a script re-uses the cache, and
`03_run_listwise.py --cache_only` stops instead of loading the model when a window is missing.
The Flan-T5 study checkpoints every finished query in `cache/flant5/<set>_flant5l_<method>_top<N>.jsonl` and skips
finished methods, so it can be stopped and re-run at any time.
RankZephyr prompts are fitted to its 4096-token context (`--context_limit`), and generation uses chunked prefill so that
a 7B model in 4-bit stays under 5 GB of GPU memory.
