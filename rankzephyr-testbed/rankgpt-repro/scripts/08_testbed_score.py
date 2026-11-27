"""Step 8: convert our re-ranked runs to the testbed format and score them with the shared script (against ce).

For each tag, runs/<set>/<tag>_top<hits>.trec gives the re-ranked order of the top candidates; the untouched
first-stage tail is appended below so that every query keeps its 100 documents (Recall@100 cannot change).

Usage:
  python scripts/08_testbed_score.py --tag ce_minilm --hits 50 --method "cross-encoder on BM25 top-50"
  python scripts/08_testbed_score.py --tag rankzephyr_w20s10 --hits 50 --arguana_hits 20 --method "RankZephyr-7B 4-bit, w20 s10"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import ROOT, RUNS, RESULTS, BEIR_SETS, jdump
from rankrepro.bm25 import read_trec_run
from rankrepro.testbed_io import to_testbed_run, candidate_order, score_with_testbed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hits", type=int, default=50)
    ap.add_argument("--arguana_hits", type=int, default=None, help="ArguAna run depth if different (e.g. 20)")
    ap.add_argument("--method", required=True, help="label for the shared table")
    ap.add_argument("--against", default="ce")
    ap.add_argument("--sets", nargs="*", default=list(BEIR_SETS))
    ap.add_argument("--allow_partial", action="store_true", help="score only the queries present (uses our own stats, not testbed.py)")
    args = ap.parse_args()

    run_dir = ROOT / "testbed_runs" / f"{args.tag}_top{args.hits}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in run_dir.glob("*.json"):
        f.unlink()
    written = []
    for name in args.sets:
        hits = args.arguana_hits if (name == "arguana" and args.arguana_hits) else args.hits
        trec = RUNS / name / f"{args.tag}_top{hits}.trec"
        if not trec.exists():
            print(f"[{name}] missing {trec.name}, skipped")
            continue
        order = {q: [d for d, _ in v] for q, v in read_trec_run(trec).items()}
        cands = candidate_order(name)
        missing = [q for q in cands if q not in order]
        if missing and not args.allow_partial:
            print(f"[{name}] {len(missing)} queries not in the run (partial run); skipped (use --allow_partial)")
            continue
        run = to_testbed_run(order, {q: cands[q] for q in order} if args.allow_partial else cands)
        json.dump(run, open(run_dir / f"{name}.json", "w"))
        written.append(name)
        print(f"[{name}] wrote {len(run)} queries to {run_dir / (name + '.json')}")
    if not written:
        return
    if args.allow_partial:
        print("partial runs written; testbed.py score needs every query, so no shared scoring was run")
        return
    res, out = score_with_testbed(run_dir, args.method, against=args.against,
                                  out=RESULTS / f"testbed_{args.tag}_top{args.hits}.json")
    print(out)
    jdump(res, RESULTS / f"testbed_{args.tag}_top{args.hits}.json")


if __name__ == "__main__":
    main()
