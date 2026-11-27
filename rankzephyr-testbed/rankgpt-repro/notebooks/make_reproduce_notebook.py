"""Generates the course submission notebook ir2-testbed/pairs/13-rankgpt/reproduce.ipynb (run with the conda env python).

The notebook reproduces one key result of RankGPT — Table 3 (NovelEval) — by replaying our cached RankZephyr windows
(no GPU needed; delete the cache file to regenerate them on a GPU), and shows the two other rows we add to the paper's
story: the permutation-distillation effect (Table 7) and the testbed row (RankZephyr on BM25 top-50 vs the ce baseline).
"""
import os
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RANKGPT_TESTBED", HERE.parents[1] / "ir2-testbed")) / "pairs" / "13-rankgpt" / "reproduce.ipynb"

nb = nbf.v4.new_notebook()
c = []

c.append(nbf.v4.new_markdown_cell("""# 13 — RankGPT: reproducing Table 3 (NovelEval) with an open 7B model

Sun et al. (EMNLP 2023) show that a chat LLM can re-rank passages by reading 20 numbered passages and writing a
permutation (`[2] > [3] > [1]`). **NovelEval** (their Table 3) is a set of 21 questions written after the models'
training data, each with 20 judged passages, so the model cannot have memorised the answers.

We replace GPT-4 (no API budget) by **RankZephyr-7B** (Pradeep et al. 2023, a Zephyr-7B fine-tuned on RankGPT
permutations) in 4-bit on an 8 GB laptop GPU. Every LLM window is cached in `rankgpt-repro/cache/listwise/`, so this
notebook replays the cached windows and needs no GPU; delete `cache/listwise/rankzephyr_noveleval.jsonl` to regenerate
them (about 25 minutes on an RTX 4060).

Requirements: the research repository `rankgpt-repro` next to this testbed (or `RANKGPT_REPRO` pointing to it) with its
conda environment active (`rankgpt-repro/README.md`), and `data/raw/noveleval/` (the 21 questions, from the RankGPT repo)."""))

c.append(nbf.v4.new_code_cell("""import json, os, subprocess, sys
from pathlib import Path
from IPython.display import Markdown, display

REPRO = Path(os.environ.get('RANKGPT_REPRO', Path.cwd().resolve().parents[1].parent / 'rankgpt-repro'))
assert (REPRO / 'scripts' / '04_run_noveleval.py').exists(), f'rankgpt-repro not found at {REPRO}'
PY = sys.executable
env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')

def run(*args):
    r = subprocess.run([PY, '-P', *args], cwd=REPRO, env=env, capture_output=True, text=True, encoding='utf-8')
    print('\\n'.join(l for l in (r.stdout + r.stderr).splitlines() if l.startswith('[') or 'nDCG' in l or 'Error' in l or 'Traceback' in l))
    return r.returncode

def pct(x):
    return f'{100*x:.2f}'
print('repo:', REPRO.name)"""))

c.append(nbf.v4.new_markdown_cell("""## 1. NovelEval: RankZephyr vs the paper's numbers

Three shuffled input orders (seeds 0–2, as the paper shuffles the 20 passages), plus the BM25 order and the order in
which the passages were released. nDCG@1/5/10 over the 21 questions."""))

c.append(nbf.v4.new_code_cell("""rc = run('scripts/04_run_noveleval.py', '--tag', 'rankzephyr', '--seeds', '0', '1', '2', '--orders', 'shuffled', 'bm25', 'released')
assert rc == 0
r = json.load(open(REPRO / 'results' / 'noveleval_rankzephyr.json', encoding='utf8'))
paper = {'BM25 (paper)': (33.33, 45.96, 55.77), 'monoT5-3B (paper)': (83.33, 78.38, 84.62),
         'gpt-3.5-turbo (paper)': (76.19, 74.15, 75.71), 'gpt-4 (paper)': (85.71, 87.49, 90.45),
         'RankZephyr bf16 (RankZephyr paper)': (92.86, 86.15, 89.34)}
rows = ['| system | input order | nDCG@1 | nDCG@5 | nDCG@10 |', '|---|---|---|---|---|']
for k, (a, b, d) in paper.items():
    rows.append(f'| {k} | shuffled | {a:.2f} | {b:.2f} | {d:.2f} |')
for order, o in r['orders'].items():
    for s in o['runs']:
        seed = f" seed {s['seed']}" if s.get('seed') is not None else ''
        rows.append(f"| RankZephyr-7B 4-bit (ours) | {order}{seed} | {pct(s['nDCG@1'])} | {pct(s['nDCG@5'])} | {pct(s['nDCG@10'])} |")
    if len(o['runs']) > 1:
        a = o['aggregate']
        rows.append(f"| **RankZephyr-7B 4-bit (ours)** | **{order} mean ± std** | {pct(a['nDCG@1']['mean'])} ± {pct(a['nDCG@1']['std'])} | "
                    f"{pct(a['nDCG@5']['mean'])} ± {pct(a['nDCG@5']['std'])} | {pct(a['nDCG@10']['mean'])} ± {pct(a['nDCG@10']['std'])} |")
display(Markdown('\\n'.join(rows)))"""))

c.append(nbf.v4.new_markdown_cell("""Reading: the open 7B model reaches the paper's GPT-4 level on questions no model has seen (nDCG@10 ≈ 89 vs 90.45),
far above gpt-3.5-turbo (75.71); the input order moves nDCG@1 by a few points and nDCG@10 by less than one.
All 105 windows were well-formed permutations (one missing id in 420)."""))

c.append(nbf.v4.new_markdown_cell("""## 2. Permutation distillation (Table 7, small scale) on the testbed

The paper distils ChatGPT's permutations of 10K MS MARCO queries into a cross-encoder with RankNet and shows that this
beats training the same model on the MS MARCO labels of the same queries. We did the same with a 22M MiniLM-L6 student
(`scripts/05_distill.py`) and score both students with the shared `testbed.py score --against ce`
(BM25 top-50 candidates, all queries). `ce` is the testbed's MiniLM cross-encoder trained on all of MS MARCO."""))

c.append(nbf.v4.new_code_cell("""rows = ['| student (MiniLM-L6, 22M) | dataset | nDCG@10 | ce nDCG@10 | Δ vs ce | 95% CI | p |', '|---|---|---|---|---|---|---|']
for tag in ['minilm_chatgpt', 'minilm_marco_binary']:
    p = REPRO / 'results' / f'testbed_{tag}_top50.json'
    if not p.exists():
        print('missing', p.name, '- run scripts/08_testbed_score.py --tag', tag); continue
    t = json.load(open(p, encoding='utf8'))
    for ds, d in t['datasets'].items():
        v = d['ndcg10_vs_baseline']
        rows.append(f"| {t['method']} | {ds} | {d['ndcg10']:.3f} | {d['baseline']['ndcg10']:.3f} | {v['delta']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.2g} |")
display(Markdown('\\n'.join(rows)))"""))

c.append(nbf.v4.new_markdown_cell("""Reading: with the same architecture and the same 10K queries, ChatGPT's permutations give a usable re-ranker
(within 1–4 points of `ce` on SciFact / NFCorpus) while the human binary labels collapse — the paper's Table 1 shows
the same contrast for DeBERTa-L (74.18 vs 35.35 on SciFact)."""))

c.append(nbf.v4.new_markdown_cell("""## 3. The testbed row: RankZephyr sliding windows on BM25 top-50 vs `ce`

`method.py --system rankzephyr` re-ranks the testbed's BM25 top-50 (ArguAna: top-20 after removing the query's own
document) with windows of 20 and step 10; `testbed.py score ... --against ce` gives the paired comparison below
(`results.json` in this folder). The ~3,900 windows take ~15 GPU hours; they are cached in `rankgpt-repro/cache/listwise/`."""))

c.append(nbf.v4.new_code_cell("""p = REPRO / 'results' / 'testbed_rankzephyr_w20s10_top50.json'
if p.exists():
    t = json.load(open(p, encoding='utf8'))
    rows = ['| dataset | n | RankZephyr nDCG@10 | ce nDCG@10 | Δ | 95% CI | p | Recall@100 |', '|---|---|---|---|---|---|---|---|']
    for ds, d in t['datasets'].items():
        v = d['ndcg10_vs_baseline']
        rows.append(f"| {ds} | {d['n_queries']} | {d['ndcg10']:.3f} | {d['baseline']['ndcg10']:.3f} | {v['delta']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.2g} | {d['recall100']:.3f} |")
    display(Markdown('\\n'.join(rows)))
else:
    print('full runs not scored yet:', p.name)"""))

nb["cells"] = c
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (ir2-rankgpt)", "name": "python3"}, "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print("written", OUT)
