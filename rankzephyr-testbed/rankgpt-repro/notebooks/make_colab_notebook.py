"""Generates the Colab runbook notebook (run with a python that has nbformat, e.g. the conda env):

  python notebooks/make_colab_notebook.py [--out notebooks/colab_rankgpt_repro.ipynb]

The runbook walks through every step of the optional Colab experiments of COLAB_PLAN.md, with guidance before each
code cell: setup, a prompt check and a generation check, the truncation ablation (E2), the candidate-depth run (E4),
the analysis (E1 and the paired comparisons), the demo check (E3) and the hand-back. It expects the team package
folder (rankgpt-pair13-package) on Google Drive, so that window caches and results persist across Colab sessions.
"""
import argparse
from pathlib import Path

import nbformat as nbf

MODEL = "castorini/rank_zephyr_7b_v1_full"
RUN = "!python scripts/03_run_listwise.py --model " + MODEL + " --style zephyr"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbf.v4.new_code_cell(text.strip("\n").replace("@RUN@", RUN))


cells = [md("""
# RankGPT (IR2 pair 13): Colab runbook

This notebook runs the **optional** Colab experiments of `COLAB_PLAN.md`, step by step, with the code for each step.
The reproduction itself, including the three full RankZephyr runs, was finished on a laptop GPU and is described in
`REPORT.md`. Nothing here is needed for the course submission.

| step | what | GPU time, T4 (4-bit) | GPU time, A100 (bf16) | when |
|---|---|---|---|---|
| 1–3 | setup: Drive, packages, data | none | none | every session |
| 4 | prompt check: replay 20 laptop queries from the cache | none | none | once |
| 5 | generation check: regenerate 5 laptop queries | ~5 min | ~2 min | once per GPU type |
| 6–7 | **E2** truncation ablation on SciFact: run B (window 10, passages in full) and run C (window 10, passages cut to 100 words) | B 6–9 h, C 4–6 h | B 1.1–1.9 h, C 0.8–1.2 h | if you run E2 |
| 8 | **E4** BM25 top-100 (the paper's depth) on NFCorpus or SciFact | 11–20 h | 2.2–4 h | if you run E4 |
| 9 | merge shards from parallel sessions | none | none | only with shards |
| 10 | analysis: paired differences (E2, E4) and truncation statistics (E1) | none | none | after E2 / E4 |
| 11 | **E3** the session demo on Colab | minutes | minutes | if Colab is the demo backup |
| 12 | summary table and hand-back zip | none | none | at the end |

**How to use it.** Run steps 1–3 at the start of every session (about 3 minutes). The first step that generates
(5, 6, 7 or 8) also downloads the 14 GB model to the session's local disk (5–10 minutes, once per session). Run steps 4
and 5 once before spending GPU hours, then the experiment you chose. E2 means B **and** C: B alone differs from the
laptop's main run A in two things at once (window size and passage length).

**Nothing is lost on a disconnect.** Every LLM window is appended to `cache/listwise/<tag>_<dataset>.jsonl` on Drive as
soon as it is generated. Start a new session, run steps 1–3 and the same experiment cell again: the cached windows are
replayed in seconds and the run continues where it stopped.

**Quantisation.** `4bit` + `float16` works on every GPU and is what the laptop used. `none` + `bfloat16` (L4, A100) is
3–5 times faster, but its answers differ from the laptop's, so only differences between runs made with the same setting
are clean. Step 5 measures this for the GPU you have.
"""),

md("""
## Part 1. Setup (every session)

### Step 1. Mount Google Drive and find the package
Before the first session, upload the whole folder `rankgpt-pair13-package` (about 110 MB) to the top level of your
Google Drive ("My Drive"). Then choose a GPU: *Runtime → Change runtime type → T4 GPU* (free) or L4 / A100 (Colab Pro).
If the folder is somewhere else, change `PACKAGE` below.

Expected output: the GPU name and memory, then the project folders (`cache`, `data`, `results`, `scripts`, `src`, ...).
"""),

code("""
#@title Step 1. Mount Drive, locate the package, check the GPU
from google.colab import drive
drive.mount('/content/drive')
import os, sys, glob, json
PACKAGE = '/content/drive/MyDrive/rankgpt-pair13-package'   #@param {type:"string"}
PROJECT = f'{PACKAGE}/rankgpt-repro'
PAIR = f'{PACKAGE}/pair13-submission'
assert os.path.isdir(PROJECT), f'{PROJECT} not found: upload rankgpt-pair13-package to My Drive, or fix PACKAGE'
os.chdir(PROJECT)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
print('project:', PROJECT)
print(sorted(os.listdir('.')))
"""),

md("""
### Step 2. Install the Python packages (2–3 minutes)
Colab already has PyTorch with CUDA. `transformers` is pinned to the laptop's version (5.23.0): the window cache is keyed
by the exact prompt text, and the prompt comes from the tokenizer's chat template. If the pinned version cannot be
installed, remove `==5.23.0`, run the cell again and let step 4 tell whether the prompts are unchanged. Model files go
to the session's local disk (`/content/hf_cache`), not to Drive.

Expected output: the versions of torch, transformers and bitsandbytes, and `CUDA True`.
"""),

code("""
#@title Step 2. Install packages
%pip install -q "transformers==5.23.0" accelerate bitsandbytes sentence-transformers bm25s PyStemmer pytrec-eval-terrier ftfy openai tiktoken sentencepiece protobuf
import torch, transformers, bitsandbytes
print('torch', torch.__version__, '| transformers', transformers.__version__, '| bitsandbytes', bitsandbytes.__version__, '| CUDA', torch.cuda.is_available())
os.environ['HF_HOME'] = '/content/hf_cache'   # model weights on the local disk, downloaded once per session (~14 GB)
os.environ['PYTHONUTF8'] = '1'
"""),

md("""
### Step 3. Check the data (1 minute)
The package contains the course-testbed BM25 candidates of SciFact and NFCorpus (`data/processed`), their BEIR qrels and
corpora (`data/raw/beir`), the laptop's window caches (`cache/listwise`) and results (`results`). If a BEIR folder is
missing, the cell downloads it (a few MB from the BEIR server).

Expected output: `{'scifact': 300, 'nfcorpus': 323} queries with candidates`, then the line count of each window cache
(one line per cached LLM window: 1,200 for SciFact, 1,292 for NFCorpus, 1,406 for ArguAna).
"""),

code("""
#@title Step 3. Check the data
for d in ['scifact', 'nfcorpus']:
    assert os.path.exists(f'data/processed/{d}/candidates.jsonl'), f'data/processed/{d}/candidates.jsonl missing: it comes from the laptop (course-testbed BM25 candidates)'
    if not os.path.exists(f'data/raw/beir/{d}/qrels/test.tsv'):
        print('downloading BEIR', d)
        !mkdir -p data/raw/beir && wget -q -O data/raw/beir/{d}.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{d}.zip && unzip -q -o data/raw/beir/{d}.zip -d data/raw/beir/ && rm data/raw/beir/{d}.zip
sys.path.insert(0, 'src')
from rankrepro.data import load_candidates
print({d: len(load_candidates(d, 100)) for d in ['scifact', 'nfcorpus']}, 'queries with candidates')
!wc -l cache/listwise/*.jsonl
"""),

md("""
## Part 2. Checks (once, before spending GPU hours)

### Step 4. Prompt check (1 minute, no GPU work)
Replays the first 20 SciFact queries of the laptop's main run (A) with `--cache_only`: the prompts are rebuilt here and
looked up in a copy of the laptop's cache, and the model is never loaded.

- **Pass**: 80 of 80 windows come from the cache and the 20 nDCG@10 values equal the laptop's.
- **Fail**: a prompt rendered here differs from the laptop's, usually because of another `transformers` version (step 2).
  The experiments still run after a failure, but laptop windows cannot be reused and any comparison with run A must be
  read with care.

The check deletes its temporary files.
"""),

code("""
#@title Step 4. Prompt check: replay 20 SciFact queries of run A from the laptop cache
import shutil
assert os.path.exists('cache/listwise/rankzephyr_scifact.jsonl') and os.path.exists('results/scifact_rankzephyr_w20s10_top50.json'), 'the laptop cache or results are missing from the package'
shutil.copy('cache/listwise/rankzephyr_scifact.jsonl', 'cache/listwise/selfcheck_scifact.jsonl')
@RUN@ --set scifact --hits 50 --window 20 --step 10 --quant 4bit --dtype float16 --tag selfcheck --limit 20 --save_every 20 --cache_only
ok = os.path.exists('results/scifact_selfcheck_w20s10_top50.json')
if ok:
    ref = json.load(open('results/scifact_rankzephyr_w20s10_top50.json', encoding='utf-8'))['per_query_ndcg10']
    chk = json.load(open('results/scifact_selfcheck_w20s10_top50.json', encoding='utf-8'))
    ok = chk['extra']['windows_cached'] == chk['extra']['windows'] and all(abs(v - ref[q]) < 1e-9 for q, v in chk['per_query_ndcg10'].items())
    print('windows from the laptop cache:', chk['extra']['windows_cached'], 'of', chk['extra']['windows'], '| nDCG@10 of the 20 queries:', round(100 * chk['nDCG@10'], 2))
for f in ['cache/listwise/selfcheck_scifact.jsonl', 'results/scifact_selfcheck_w20s10_top50.json',
          'results/scifact_selfcheck_w20s10_top50_windows.jsonl', 'runs/scifact/selfcheck_w20s10_top50.trec']:
    if os.path.exists(f):
        os.remove(f)
print('PROMPT CHECK PASSED: same prompts and same rankings as on the laptop' if ok else
      'PROMPT CHECK FAILED: the prompts rendered here differ from the laptop (see step 2)')
"""),

md("""
### Step 5. Generation check (about 5 minutes on a T4, 2 on an A100, plus the model download)
Step 4 shows that the prompts are the same; this step shows whether the model's answers are the same on this GPU. It
regenerates the first 5 SciFact queries of run A (20 windows) under a temporary tag, so that nothing comes from a cache,
and compares the answers with the laptop's (`scripts/12_check_generation.py`). Set `QUANT` / `DTYPE` to what you will
use for the experiments.

- **identical** (expected with `4bit`, but not guaranteed on other hardware): runs made here can be compared with run A.
- **different**: compare only runs made here with each other. For E2, B − C stays clean; for C − A, also make run A here
  (step 6, `custom`: tag `rankzephyr_colab`, dataset scifact, hits 50, window 20, step 10, 1,200 windows) and set `A_RUN`
  in step 10. For E4, make the top-50 run here too (same, dataset nfcorpus, 1,292 windows) and set `TOP50_RUN`.

On the laptop (RTX 4060, 4-bit) the same check gave 4 of 4 identical windows. The report is kept in
`results/generation_check_*.json`; the temporary run is deleted.
"""),

code("""
#@title Step 5. Generation check: regenerate 5 SciFact queries and compare with the laptop
QUANT = '4bit'      #@param ["4bit", "8bit", "none"]
DTYPE = 'float16'   #@param ["float16", "bfloat16"]
N_QUERIES = 5       #@param {type:"integer"}
if os.path.exists('cache/listwise/gencheck_scifact.jsonl'):
    os.remove('cache/listwise/gencheck_scifact.jsonl')   # a leftover cache would turn the check into a replay
@RUN@ --set scifact --hits 50 --window 20 --step 10 --quant {QUANT} --dtype {DTYPE} --tag gencheck --limit {N_QUERIES} --save_every 1
!python scripts/12_check_generation.py --set scifact --run gencheck_w20s10_top50 --ref rankzephyr_w20s10_top50 --out results/generation_check_scifact_{QUANT}_{DTYPE}.json
for f in ['cache/listwise/gencheck_scifact.jsonl', 'results/scifact_gencheck_w20s10_top50.json',
          'results/scifact_gencheck_w20s10_top50_windows.jsonl', 'runs/scifact/gencheck_w20s10_top50.trec']:
    if os.path.exists(f):
        os.remove(f)
"""),

md("""
## Part 3. Experiments (choose what to run)

### Step 6. One run at a time: E2 run B or C, or a custom run
- **B**: SciFact, BM25 top-50, window 10 / step 5, passages in full (up to 200 words; 10 of them fit into 4,096 tokens).
  2,700 windows, 9 per query.
- **C**: the same windows, passages cut to 100 words (`--passage_words 100`, about the cut of run A). 2,700 windows.
- **custom**: any other setting, e.g. a shard for a parallel session (step 9), or run A on this GPU (step 5).

Run B first, then C, with the `QUANT` / `DTYPE` of step 5. The cell prints a line every 10 queries: queries done,
windows (and how many came from the cache), share of well-formed answers, seconds per query, seconds of the last
window. A free T4 session usually ends before a full run: start a new session, run steps 1–3 and this cell again.

**Parallel sessions** (two accounts or two runtimes): choose `custom`, give each session its own `TAG` with a dash
suffix (`rankzephyr_abl-a`, `rankzephyr_abl-b`, ...) and its own `OFFSET` / `LIMIT` (for example 0 / 150 and 150 / 150),
keep the variant's settings (B: window 10, step 5, words 0; C: the same with words 100), then merge in step 9. Two
sessions must never write the same cache file.
"""),

code("""
#@title Step 6. One run (re-run the same cell after a disconnect)
VARIANT = 'B: window 10/5, passages in full'   #@param ["B: window 10/5, passages in full", "C: window 10/5, passages cut to 100 words", "custom"]
QUANT = '4bit'      #@param ["4bit", "8bit", "none"]
DTYPE = 'float16'   #@param ["float16", "bfloat16"]
#@markdown Used only by `custom`:
TAG = 'rankzephyr_abl-a'   #@param {type:"string"}
DATASET = 'scifact'        #@param ["scifact", "nfcorpus"]
HITS = 50                  #@param {type:"integer"}
WINDOW = 10                #@param {type:"integer"}
STEP = 5                   #@param {type:"integer"}
PASSAGE_WORDS = 0          #@param {type:"integer"}
OFFSET = 0                 #@param {type:"integer"}
LIMIT = 0                  #@param {type:"integer"}
PRESETS = {'B': ('rankzephyr_abl', 'scifact', 50, 10, 5, 0, 0, 0),
           'C': ('rankzephyr_abl_pw100', 'scifact', 50, 10, 5, 100, 0, 0)}
tag, dataset, hits, window, step, words, offset, limit = PRESETS.get(
    VARIANT[0], (TAG, DATASET, HITS, WINDOW, STEP, PASSAGE_WORDS, OFFSET, LIMIT))
extra = ' '.join(x for x in [f'--passage_words {words}' if words else '', f'--offset {offset}' if offset else '',
                             f'--limit {limit}' if limit else ''] if x)
print(f'run {dataset}_{tag}_w{window}s{step}_top{hits} | cache cache/listwise/{tag}_{dataset}.jsonl | {QUANT} {DTYPE} {extra}')
@RUN@ --set {dataset} --hits {hits} --window {window} --step {step} --quant {QUANT} --dtype {DTYPE} --tag {tag} --save_every 10 {extra}
"""),

md("""
### Step 7. E2 in one session (L4 / A100)
Runs B and then C in one go: about 2–3 hours on an A100 with `none` + `bfloat16`, 4–5 hours on an L4. Interrupted? Run
the cell again: the finished windows of both runs come from the cache.
"""),

code("""
#@title Step 7. E2: B then C
QUANT = 'none'      #@param ["4bit", "8bit", "none"]
DTYPE = 'bfloat16'  #@param ["float16", "bfloat16"]
for tag, words in [('rankzephyr_abl', 0), ('rankzephyr_abl_pw100', 100)]:
    extra = f'--passage_words {words}' if words else ''
    @RUN@ --set scifact --hits 50 --window 10 --step 5 --quant {QUANT} --dtype {DTYPE} --tag {tag} --save_every 10 {extra}
"""),

md("""
### Step 8. E4: candidate depth top-100 (the paper's setting)
The laptop runs re-rank the BM25 top-50 (4 windows per query); the paper re-ranks the top-100 (9 windows). On NFCorpus,
35% of the queries have a relevant document at BM25 ranks 51–100; on SciFact only 3%, so NFCorpus is the informative
choice. 2,907 windows for NFCorpus, 2,700 for SciFact: 11–20 hours on a T4 (several sessions), 2.2–4 hours on an A100.
The run has its own tag (`rankzephyr_depth`), so it never touches the laptop's main cache.
"""),

code("""
#@title Step 8. E4: BM25 top-100, window 20 / step 10
DATASET = 'nfcorpus'  #@param ["nfcorpus", "scifact"]
QUANT = '4bit'        #@param ["4bit", "8bit", "none"]
DTYPE = 'float16'     #@param ["float16", "bfloat16"]
@RUN@ --set {DATASET} --hits 100 --window 20 --step 10 --quant {QUANT} --dtype {DTYPE} --tag rankzephyr_depth --save_every 10
"""),

md("""
### Step 9. Only after parallel sessions: merge the shard caches, then build the full run
Merges `cache/listwise/<TAG>-*_<dataset>.jsonl` (the shards of step 6) into `cache/listwise/<TAG>_<dataset>.jsonl`,
skipping duplicates, then builds the full run from the cache with `--cache_only` (minutes, no GPU work). If it stops
with "a window is not in the cache", a shard is not finished: finish it in step 6 and merge again. Use the shards'
`QUANT` / `DTYPE`.
"""),

code("""
#@title Step 9. Merge shards and build the full run from the cache
TAG = 'rankzephyr_abl'   #@param ["rankzephyr_abl", "rankzephyr_abl_pw100", "rankzephyr_depth"]
DATASET = 'scifact'      #@param ["scifact", "nfcorpus"]
QUANT = '4bit'           #@param ["4bit", "8bit", "none"]
DTYPE = 'float16'        #@param ["float16", "bfloat16"]
SETTINGS = {'rankzephyr_abl': (50, 10, 5, 0), 'rankzephyr_abl_pw100': (50, 10, 5, 100), 'rankzephyr_depth': (100, 20, 10, 0)}
hits, window, step, words = SETTINGS[TAG]
extra = f'--passage_words {words}' if words else ''
!python scripts/merge_caches.py "cache/listwise/{TAG}-*_{DATASET}.jsonl" --into {TAG}
@RUN@ --set {DATASET} --hits {hits} --window {window} --step {step} --quant {QUANT} --dtype {DTYPE} --tag {TAG} --cache_only {extra}
"""),

md("""
## Part 4. Analysis (no GPU)

### Step 10. Paired differences and truncation statistics
Compares the finished runs query by query (paired t-test and 10,000-sample bootstrap 95% CI,
`scripts/11_compare_runs.py`) and reports how much of each passage the model saw (`scripts/10_truncation_analysis.py`,
E1). Runs that do not exist yet are skipped. The tables are saved as `results/compare_*.md`.

Reading E2 (SciFact, 300 queries, nDCG@10 points):
- **B − C** is the cost of the 4,096-token cut with the windows held fixed. Not significant and under 1 point: the cut
  costs (almost) nothing. Significant and at least 2 points: window 20 trades passage text for comparison range; report
  it together with the cost (9 windows per query instead of 4).
- **C − A** is the effect of the window size (10 vs 20) at the same cut. Clean only if step 5 said "identical", or if
  `A_RUN` is a run A made on this GPU.
- With 300 queries the paired test resolves differences of about 2–3 points (run A's 95% CI against `ce` is ±2.9).

Reading E4: **top100 − top50** on NFCorpus. Recall@100 cannot change (same candidates); nDCG@10 can, because relevant
documents from BM25 ranks 51–100 can now reach the top 10.
"""),

code("""
#@title Step 10. Compare runs
A_RUN = 'rankzephyr_w20s10_top50'       #@param {type:"string"}
TOP50_RUN = 'rankzephyr_w20s10_top50'   #@param {type:"string"}
from IPython.display import Markdown, display
def have(dataset, run):
    return os.path.exists(f'results/{dataset}_{run}.json')
e2 = [(label, run) for label, run in [('B', 'rankzephyr_abl_w10s5_top50'), ('C', 'rankzephyr_abl_pw100_w10s5_top50')] if have('scifact', run)]
if e2:
    labels = ' '.join(['A'] + [label for label, _ in e2])
    runs = ' '.join([A_RUN] + [run for _, run in e2])
    a_tag = A_RUN.rsplit('_top', 1)[0]
    !python scripts/11_compare_runs.py --set scifact --labels {labels} --runs {runs} --out results/compare_scifact_e2.md > /dev/null
    display(Markdown(open('results/compare_scifact_e2.md', encoding='utf-8').read()))
    !python scripts/10_truncation_analysis.py --sets scifact --tags {a_tag} rankzephyr_abl_w10s5 rankzephyr_abl_pw100_w10s5
else:
    print('E2: no B or C run yet')
for dataset in ['nfcorpus', 'scifact']:
    if have(dataset, 'rankzephyr_depth_w20s10_top100'):
        !python scripts/11_compare_runs.py --set {dataset} --labels top50 top100 --runs {TOP50_RUN} rankzephyr_depth_w20s10_top100 --out results/compare_{dataset}_e4.md > /dev/null
        display(Markdown(open(f'results/compare_{dataset}_e4.md', encoding='utf-8').read()))
        !python scripts/10_truncation_analysis.py --sets {dataset} --tags rankzephyr_depth_w20s10 --hits 100
    else:
        print(f'E4 {dataset}: no top-100 run yet')
"""),

md("""
## Part 5. Optional: the session demo on Colab (E3)

### Step 11. Run the course submission's demo here
Only needed if Colab is the backup for the session demo (the laptop is the main plan). The cell copies the submission
folder of the package into a fresh clone of the course testbed, builds the SciFact BM25 and `ce` baseline runs (a few
minutes), replays the cached hero query of `demo.md`, then answers one free-text query: BM25 over the corpus, `ce` on
its top-100 and one RankZephyr window on its top-20 (about 14 s once the model is loaded). **Not yet tested on Colab.**

`demo.py --interactive` keeps the index and the model in memory between questions, but it reads from a terminal; in a
notebook, run `--query` once per question (index and model are reloaded each time, about a minute).
"""),

code("""
#@title Step 11. Demo check (E3)
QUERY = 'Vitamin D supplementation prevents fractures in older adults.'   #@param {type:"string"}
assert os.path.isdir(PAIR), f'{PAIR} not found: it is part of the package'
%pip install -q rank-bm25 nltk scikit-learn
!test -d /content/ir2-testbed || git clone -q --depth 1 https://github.com/kimgerdes/ir2-testbed /content/ir2-testbed
!rm -rf /content/ir2-testbed/pairs/13-rankgpt && mkdir -p /content/ir2-testbed/pairs && cp -r "{PAIR}" /content/ir2-testbed/pairs/13-rankgpt
os.environ['RANKGPT_REPRO'] = PROJECT
%cd /content/ir2-testbed
!python testbed.py baselines --systems bm25 ce --datasets scifact
!python pairs/13-rankgpt/demo.py hero
!python pairs/13-rankgpt/demo.py --dataset scifact --query "{QUERY}"
%cd {PROJECT}
"""),

md("""
## Part 6. Hand-back

### Step 12. Summary table and a zip of the new outputs
Rebuilds `results/summary.md` with every run, then zips this notebook's outputs (new window caches, run results and
window logs, TREC runs, comparisons, checks) into `colab_outputs_<date>.zip` in the package folder on Drive. Send the
zip, or share the Drive folder. On the laptop, unzip it into `rankgpt-repro/` and merge the caches with
`scripts/merge_caches.py` (`COLAB_PLAN.md`, "Bringing results back").
"""),

code("""
#@title Step 12. Summary and hand-back zip
import time, zipfile
!python scripts/07_report.py > /dev/null
patterns = ['cache/listwise/rankzephyr_abl*.jsonl', 'cache/listwise/rankzephyr_depth*.jsonl', 'cache/listwise/rankzephyr_colab*.jsonl',
            'results/*rankzephyr_abl*', 'results/*rankzephyr_depth*', 'results/*rankzephyr_colab*', 'results/compare_*',
            'results/generation_check_*', 'results/truncation.json', 'results/summary.md',
            'runs/*/rankzephyr_abl*', 'runs/*/rankzephyr_depth*', 'runs/*/rankzephyr_colab*']
files = sorted({f for p in patterns for f in glob.glob(p)})
out = f'{PACKAGE}/colab_outputs_{time.strftime("%Y%m%d_%H%M")}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f)
print(len(files), 'files ->', out)
for f in files:
    print('  ', f)
"""),

md("""
## Appendix. Troubleshooting and conventions

| symptom | cause | what to do |
|---|---|---|
| step 1: `... not found` | the folder is not at `My Drive/rankgpt-pair13-package` | move it, or change `PACKAGE` |
| step 2: pip cannot install `transformers==5.23.0` | conflict with Colab's torch | remove the pin, re-run, read step 4 |
| error from `bitsandbytes` when the model loads | CUDA version mismatch | `%pip install -U bitsandbytes`, *Runtime → Restart session*, steps 1–3; or `QUANT='none'` + `bfloat16` on an L4 / A100 |
| CUDA out of memory | another model still in memory | *Runtime → Restart session*, steps 1–3; 4-bit RankZephyr needs about 5 GB |
| the run stops when the session ends | Colab time limit | new session, steps 1–3, the same cell: finished windows are replayed |
| step 4 fails | the prompts differ (transformers version) | see step 2; the runs still work, comparisons with run A need care |
| step 5 says "different" | the GPU or the quantisation changes the answers | compare only runs made here; make run A or the top-50 run here |
| step 9: "a window is not in the cache" | a shard is not finished | finish it in step 6, merge again |
| Drive write error | Drive sync hiccup | re-run the cell; a half-written cache line is skipped when the cache is read, at worst one window is generated again |

**Names.** A run is `<dataset>_<tag>_w<window>s<step>_top<hits>`. Its files: `results/<run>.json` (scores, per-query
nDCG@10, settings), `results/<run>_windows.jsonl` (one line per window: input passages, raw answer, parsed order),
`runs/<dataset>/<tag>_w<window>s<step>_top<hits>.trec`, and the window cache `cache/listwise/<tag>_<dataset>.jsonl`
(shared by all runs with that tag, append-only).

**Rules.** Never delete or edit a cache file by hand. Never let two sessions write the same tag. Run B and C with the same
quantisation. Results go into the report only; the course submission keeps run A.
"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("colab_rankgpt_repro.ipynb")))
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
                      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}
    nbf.validate(nb)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print("written", out, f"({len(cells)} cells)")


if __name__ == "__main__":
    main()
