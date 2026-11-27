#!/usr/bin/env bash
# Rebuilds the course submission (../ir2-testbed/pairs/13-rankgpt) from the finished R3 runs:
# copies the window caches, replays them through the submission's method.py (GPU hidden: every window must be cached),
# scores the runs with the shared testbed.py, checks they equal the research runs, regenerates the demo candidates and
# re-executes reproduce.ipynb. Run after scripts/overnight_r3.sh has written results/logs/R3.done.
set -e
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
P="python"   # set to your Python interpreter
PAIR="../ir2-testbed/pairs/13-rankgpt"
METHOD="RankGPT (RankZephyr-7B 4-bit, BM25 top-50)"
if [ ! -f results/logs/R3.done ]; then echo "results/logs/R3.done missing: the full runs are not finished"; exit 1; fi
for s in scifact nfcorpus arguana; do
  if [ ! -f "testbed_runs/rankzephyr_w20s10_top50/$s.json" ]; then echo "$s: no complete testbed run (see results/logs/08_rankzephyr.log)"; exit 1; fi
done

echo "[1/5] caches -> $PAIR/cache"
mkdir -p "$PAIR/cache"
for s in scifact nfcorpus arguana; do cp "cache/listwise/rankzephyr_$s.jsonl" "$PAIR/cache/"; done

echo "[2/5] method.py replay (GPU hidden)"
( cd ../ir2-testbed && CUDA_VISIBLE_DEVICES=-1 "$P" -P pairs/13-rankgpt/method.py --system rankzephyr )

echo "[3/5] testbed.py score"
( cd ../ir2-testbed && "$P" -P testbed.py score pairs/13-rankgpt/runs --method "$METHOD" --pair 13-rankgpt --against ce )
"$P" -P - <<'PY'
import json
for name, hits in [("scifact", 50), ("nfcorpus", 50), ("arguana", 50)]:
    a = json.load(open(f"../ir2-testbed/pairs/13-rankgpt/runs/{name}.json"))
    b = json.load(open(f"testbed_runs/rankzephyr_w20s10_top50/{name}.json"))
    order = lambda r, q: sorted(r[q], key=r[q].get, reverse=True)
    diff = [q for q in a if order(a, q) != order(b, q)]
    print(f"  {name}: {len(a)} queries, same as the research run: {set(a) == set(b) and not diff}")
PY

echo "[4/5] demo candidates -> docs/demo_queries.md"
"$P" -P scripts/09_demo.py --worst --out docs/demo_queries.md

echo "[5/5] reproduce.ipynb"
export RANKGPT_REPRO="$(pwd -W 2>/dev/null || pwd)"
"$P" -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ir2-rankgpt --ExecutePreprocessor.timeout=900 "$PAIR/reproduce.ipynb"
echo "[done] now update the ArguAna rows in $PAIR/README.md, demo.md and docs/local_round_summary.md"
