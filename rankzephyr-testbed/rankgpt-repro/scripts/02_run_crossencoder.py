"""Step 2: cross-encoder re-ranking of the BM25 candidates (BEIR sets) and of the NovelEval candidates.

Also used to evaluate the distilled students (pass --ce_model models/<student>).

Usage:
  python scripts/02_run_crossencoder.py --sets scifact nfcorpus arguana --hits 50 100 \
      --ce_model cross-encoder/ms-marco-MiniLM-L-6-v2 --tag ce_minilm --noveleval
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import BEIR_SETS, ensure_dirs
from rankrepro.data import load_beir, load_candidates, load_noveleval
from rankrepro.crossencoder import CrossEncoderScorer, rerank_items, evaluate_and_save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(BEIR_SETS))
    ap.add_argument("--hits", nargs="*", type=int, default=[50])
    ap.add_argument("--ce_model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--tag", default="ce_minilm")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries of each set")
    ap.add_argument("--noveleval", action="store_true")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()
    ensure_dirs()

    scorer = CrossEncoderScorer(args.ce_model, max_length=args.max_length, batch_size=args.batch_size)
    for name in args.sets:
        _, _, qrels = load_beir(name)
        items = load_candidates(name)
        if args.limit:
            items = items[: args.limit]
            qrels = {it["qid"]: qrels[it["qid"]] for it in items}
        for h in args.hits:
            run, spq = rerank_items(scorer, items, h)
            evaluate_and_save(run, qrels, name, args.tag, h, args.ce_model,
                              extra={"seconds_per_query": spq, "limit": args.limit, "max_length": args.max_length})
    if args.noveleval:
        queries, qrels, cands = load_noveleval()
        items = [{"qid": q, "query": queries[q], "hits": cands[q]} for q in queries]
        run, spq = rerank_items(scorer, items, 20)
        evaluate_and_save(run, qrels, "noveleval", args.tag, 20, args.ce_model, extra={"seconds_per_query": spq})


if __name__ == "__main__":
    main()
