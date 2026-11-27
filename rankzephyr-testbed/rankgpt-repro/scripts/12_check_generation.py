"""Step 12: does this machine generate the same RankZephyr outputs as a reference run? (no GPU; compares two window logs)

Differences between two runs are only clean when both were made with the same model outputs. Before comparing a run
made on another GPU (e.g. Colab) with the laptop's main run, regenerate a few queries there under a new tag, so that
nothing comes from the cache, and compare the two window logs:

  python scripts/03_run_listwise.py --set scifact --hits 50 --tag gencheck --limit 5
  python scripts/12_check_generation.py --set scifact --run gencheck_w20s10_top50 --ref rankzephyr_w20s10_top50

Windows are matched by (query, start position). A window is comparable only when both runs fed it the same passages
in the same order; after a window whose output differs, the later windows of that query get different inputs.
Reports the share of comparable windows with an identical response and how many queries got the same nDCG@10.

Usage: python scripts/12_check_generation.py --set scifact --run <run name> --ref <run name> [--out file.json]
  run names as step 3 writes them: <tag>_w<W>s<S>_top<N>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import RESULTS, jdump, jload


def windows(path):
    out = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            w = json.loads(line)
            out[(w["qid"], w["start"])] = w
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--run", required=True, help="the new run, e.g. gencheck_w20s10_top50")
    ap.add_argument("--ref", required=True, help="the reference run, e.g. rankzephyr_w20s10_top50")
    ap.add_argument("--out", default=None, help="default: results/generation_check_<set>_<run>.json")
    args = ap.parse_args()

    paths = {k: (RESULTS / f"{args.set}_{name}.json", RESULTS / f"{args.set}_{name}_windows.jsonl")
             for k, name in (("run", args.run), ("ref", args.ref))}
    for k, (r, w) in paths.items():
        if not r.exists() or not w.exists():
            sys.exit(f"{k}: {r.name} or {w.name} not found in {RESULTS}")
    run_r, ref_r = jload(paths["run"][0]), jload(paths["ref"][0])
    run_w, ref_w = windows(paths["run"][1]), windows(paths["ref"][1])

    common = [k for k in run_w if k in ref_w]
    same_input = [k for k in common if run_w[k]["docids_in"] == ref_w[k]["docids_in"]]
    same_text = [k for k in same_input if run_w[k]["response"].strip() == ref_w[k]["response"].strip()]
    same_perm = [k for k in same_input if run_w[k]["perm"] == ref_w[k]["perm"]]
    uncached = sum(1 for k in run_w if not run_w[k].get("cached"))
    pq_run, pq_ref = run_r["per_query_ndcg10"], ref_r["per_query_ndcg10"]
    qids = [q for q in pq_run if q in pq_ref]
    diffs = {q: pq_run[q] - pq_ref[q] for q in qids}
    same_q = [q for q, d in diffs.items() if abs(d) < 1e-9]
    mean_diff = sum(diffs.values()) / len(diffs) if diffs else float("nan")
    quant = {"run": (run_r.get("extra") or {}).get("quant"), "ref": (ref_r.get("extra") or {}).get("quant")}

    print(f"[{args.set}] {args.run} vs {args.ref}  (quantisation: {quant['run']} vs {quant['ref']})")
    print(f"  windows in the new run: {len(run_w)} ({uncached} generated here, {len(run_w) - uncached} from a cache)")
    print(f"  windows at the same position in both runs: {len(common)}; with the same input passages: {len(same_input)}")
    print(f"  identical responses: {len(same_text)} of {len(same_input)}; identical parsed orders: {len(same_perm)} of {len(same_input)}")
    print(f"  queries: {len(qids)}; same nDCG@10: {len(same_q)}; mean difference {100 * mean_diff:+.2f} points")
    if uncached == 0:
        verdict = "not a test: every window of the new run came from a cache. Re-run step 3 with a new --tag."
    elif same_input and len(same_text) == len(same_input) == len(common) == len(run_w):
        verdict = ("identical: this machine reproduces the reference outputs, so runs made here can be compared with the "
                   "reference run.")
    else:
        verdict = ("different: compare only runs made on the same hardware with the same quantisation. A difference "
                   "between two runs made here stays clean; a difference with the reference run also contains the "
                   "hardware effect measured above.")
    print("  verdict:", verdict)
    out = Path(args.out) if args.out else RESULTS / f"generation_check_{args.set}_{args.run}.json"
    jdump({"dataset": args.set, "run": args.run, "ref": args.ref, "quant": quant, "windows": len(run_w),
           "windows_generated": uncached, "windows_same_position": len(common), "windows_same_input": len(same_input),
           "identical_responses": len(same_text), "identical_orders": len(same_perm), "queries": len(qids),
           "queries_same_ndcg10": len(same_q), "mean_ndcg10_diff": mean_diff, "verdict": verdict}, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
