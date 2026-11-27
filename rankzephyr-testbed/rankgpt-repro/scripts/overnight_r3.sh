#!/usr/bin/env bash
# R3 full runs: RankZephyr-7B 4-bit sliding windows on all queries of scifact / nfcorpus (top-50) and arguana (top-20).
# Waits until R4 has released the GPU (results/logs/R4.done). Every window is cached in cache/listwise/rankzephyr_<set>.jsonl,
# so the script can be stopped and re-run at any time; after each dataset the shared testbed scorer and the summary run.
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="python"   # set to your Python interpreter
METHOD="RankGPT (RankZephyr-7B 4-bit, sliding window 20/10 on BM25 top-50; ArguAna top-20)"
mkdir -p results/logs
rm -f results/logs/R3.done
"$P" scripts/keep_awake.py results/logs/R3.done 16 > results/logs/keep_awake_r3.log 2>&1 &
while [ ! -f results/logs/R4.done ]; do sleep 120; done
echo "[R3 start $(date)]"
for spec in "scifact 50" "nfcorpus 50" "arguana 20"; do
  set -- $spec
  echo "[$1 top-$2 start $(date)]"
  "$P" -P scripts/03_run_listwise.py --set $1 --hits $2 --tag rankzephyr --save_every 10 > results/logs/03_${1}_full.log 2>&1
  "$P" -P scripts/08_testbed_score.py --tag rankzephyr_w20s10 --hits 50 --arguana_hits 20 --method "$METHOD" > results/logs/08_rankzephyr.log 2>&1
  "$P" -P scripts/07_report.py > results/logs/07_report.log 2>&1
  echo "[$1 done $(date)]"
done
echo "[R3 done $(date)]"
touch results/logs/R3.done
