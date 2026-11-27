"""Step 1b: replace data/processed/<set>/candidates.jsonl by the course testbed's BM25 candidates (Track A protocol).

Requires the testbed clone next to this project with its BM25 baseline computed
(`python testbed.py baselines --systems bm25`). The bm25s candidates of step 1 are kept as candidates_bm25s.jsonl.

Usage: python scripts/01b_candidates_from_testbed.py [--sets scifact nfcorpus arguana]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import PROC, RUNS, RESULTS, BEIR_SETS, ensure_dirs, jdump, write_jsonl
from rankrepro.bm25 import write_trec_run
from rankrepro.evaluate import evaluate_run
from rankrepro.testbed_io import testbed_candidates, TESTBED

TESTBED_BM25 = {"scifact": 0.676, "nfcorpus": 0.321, "arguana": 0.516}   # RESULTS.md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(BEIR_SETS))
    args = ap.parse_args()
    ensure_dirs()
    print("testbed:", TESTBED)
    for name in args.sets:
        rows, qrels = testbed_candidates(name)
        dst = PROC / name / "candidates.jsonl"
        if dst.exists() and not (PROC / name / "candidates_bm25s.jsonl").exists():
            shutil.move(dst, PROC / name / "candidates_bm25s.jsonl")
        write_jsonl(rows, dst)
        run = {r["qid"]: [(h["docid"], h["score"]) for h in r["hits"]] for r in rows}
        write_trec_run(run, RUNS / name / "bm25_testbed_top100.trec", tag="bm25_testbed")
        ev = evaluate_run(run, qrels)
        n_hits = [len(r["hits"]) for r in rows]
        summary = {"dataset": name, "source": "testbed bm25 (k1=1.2, b=0.75, Porter, no stopwords; 200-word docs)",
                   "n_queries": len(rows), "min_hits": min(n_hits), "mean_hits": sum(n_hits) / len(n_hits),
                   "nDCG@1": ev["nDCG@1"], "nDCG@5": ev["nDCG@5"], "nDCG@10": ev["nDCG@10"],
                   "testbed_results_md_ndcg10": TESTBED_BM25[name], "per_query_ndcg10": ev["per_query"]["10"]}
        jdump(summary, RESULTS / f"bm25_{name}.json")
        print(f"[{name}] testbed BM25 candidates: {len(rows)} queries, hits min/mean {min(n_hits)}/{summary['mean_hits']:.1f}, "
              f"nDCG@10 {ev['nDCG@10']:.3f} (RESULTS.md {TESTBED_BM25[name]})")


if __name__ == "__main__":
    main()
