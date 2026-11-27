"""Rebuild the Qwen2.5-7B NovelEval tables from the saved logs, with no model and no GPU.

Reads qwen-zero-shot/results/noveleval_qwen2.5-7b_shuffle-seed*_start0_n21.jsonl (one JSON line per query) and
prints, per seed and as mean ± sample standard deviation over the seeds:
nDCG@1/5/10 before and after re-ranking, and the format errors of the model's answers.

Usage (from the repository root):
    python scripts/summarize_qwen.py            # print the tables (Markdown)
    python scripts/summarize_qwen.py --check    # also verify the numbers reported in docs/results.md

Only the Python standard library is needed.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "qwen-zero-shot" / "results"
PATTERN = "noveleval_qwen2.5-7b_shuffle-seed*_start0_n21.jsonl"

# Numbers reported in docs/results.md and qwen-zero-shot/README.md
EXPECTED = {"after10_mean": 79.67, "after10_sd": 2.80, "before10_mean": 41.57, "complete": 32, "answers": 105}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the logs do not give the reported numbers")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    paths = sorted(RESULTS.glob(PATTERN))
    if not paths:
        sys.exit(f"no logs matching {PATTERN} in {RESULTS}")

    seeds = []
    for path in paths:
        rows = load(path)
        n = len(rows[0]["parsed_ranking"])
        avg = lambda key, k: 100 * statistics.mean(r[key][str(k)] for r in rows)
        seeds.append({
            "seed": rows[0]["shuffle_seed"],
            "queries": len(rows),
            **{f"before{k}": avg("ndcg_before", k) for k in (1, 5, 10)},
            **{f"after{k}": avg("ndcg_after", k) for k in (1, 5, 10)},
            "complete": sum(r["n_valid_distinct"] == n for r in rows),
            "duplicate": sum(r["n_duplicates"] > 0 for r in rows),
            "missing": sum(len(r["missing_ids"]) > 0 for r in rows),
            "out_of_range": sum(len(r["out_of_range"]) > 0 for r in rows),
            "stopped_early": sum(r["stopped_early"] for r in rows),
            "wall_s": statistics.mean(r["wall_s"] for r in rows),
            "plugged_in": all(r.get("plugged_in") is True for r in rows),
        })

    print("| Seed | @1 before | @1 after | @5 before | @5 after | @10 before | @10 after | "
          "Complete | Repeated id | Missing id | Out of range | Stopped early |")
    print("|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|")
    for s in seeds:
        print(f"| {s['seed']} | {s['before1']:.2f} | {s['after1']:.2f} | {s['before5']:.2f} | {s['after5']:.2f} | "
              f"{s['before10']:.2f} | {s['after10']:.2f} | {s['complete']} | {s['duplicate']} | {s['missing']} | "
              f"{s['out_of_range']} | {s['stopped_early']} |")
    cells = []
    for key in ("before1", "after1", "before5", "after5", "before10", "after10"):
        m, sd = mean_sd([s[key] for s in seeds])
        cells.append(f"{m:.2f} ± {sd:.2f}")
    totals = [sum(s[k] for s in seeds) for k in ("complete", "duplicate", "missing", "out_of_range", "stopped_early")]
    answers = sum(s["queries"] for s in seeds)
    print(f"| **mean ± sd** | " + " | ".join(cells) + " | " + " | ".join(f"{t} of {answers}" for t in totals) + " |")
    print(f"\n{len(seeds)} seeds, {answers} answers; mean wall time per call "
          f"{statistics.mean(s['wall_s'] for s in seeds):.2f} s; plugged in for every call: "
          f"{all(s['plugged_in'] for s in seeds)}")

    if args.check:
        after_m, after_sd = mean_sd([s["after10"] for s in seeds])
        before_m, _ = mean_sd([s["before10"] for s in seeds])
        got = {"after10_mean": round(after_m, 2), "after10_sd": round(after_sd, 2),
               "before10_mean": round(before_m, 2), "complete": totals[0], "answers": answers}
        wrong = {k: (got[k], v) for k, v in EXPECTED.items() if abs(got[k] - v) > 0.005}
        if wrong:
            sys.exit(f"CHECK FAILED (got, expected): {wrong}")
        print("CHECK PASSED: the logs give the numbers reported in docs/results.md")


if __name__ == "__main__":
    main()
