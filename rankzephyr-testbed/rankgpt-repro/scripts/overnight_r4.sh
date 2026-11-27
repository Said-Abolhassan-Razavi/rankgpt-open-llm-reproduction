#!/usr/bin/env bash
# R4: Flan-T5-large prompting study on SciFact (100 queries, BM25 top-50), two processes in parallel
# (each ~2 GB of GPU memory; the sort-based methods are latency-bound, so two processes nearly double throughput).
# Finished methods are skipped and finished queries are checkpointed (cache/flant5/*.jsonl): stop and re-run at any time.
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="python"   # set to your Python interpreter
COMMON="--set scifact --hits 50 --limit 100"
mkdir -p results/logs
rm -f results/logs/R4.done
"$P" scripts/keep_awake.py results/logs/R4.done 4 > results/logs/keep_awake.log 2>&1 &
echo "[R4 start $(date)]"
"$P" -P scripts/06_setwise_scifact.py $COMMON --methods pointwise.yes_no pairwise.bubblesort setwise.heapsort listwise.likelihood > results/logs/06_A.log 2>&1 &
PA=$!
"$P" -P scripts/06_setwise_scifact.py $COMMON --methods pointwise.qlm listwise.generation setwise.bubblesort pairwise.heapsort > results/logs/06_B.log 2>&1 &
PB=$!
wait $PA $PB
"$P" -P scripts/07_report.py > results/logs/07_report.log 2>&1
echo "[R4 done $(date)]"
touch results/logs/R4.done
