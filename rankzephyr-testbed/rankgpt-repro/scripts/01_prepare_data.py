"""Step 1: BM25 first stage for the three BEIR sets (top-100) and NovelEval; writes candidates with 200-word texts.

Usage:  python scripts/01_prepare_data.py [--sets scifact nfcorpus arguana] [--k 100] [--doc_words 200]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import PROC, RUNS, RESULTS, BEIR_SETS, DOC_MAX_WORDS, ensure_dirs, jdump, write_jsonl
from rankrepro.data import load_beir, doc_to_text, load_noveleval
from rankrepro.bm25 import bm25_search, write_trec_run
from rankrepro.evaluate import evaluate_run

PAPER_BM25 = {"scifact": 67.89, "nfcorpus": 30.75, "arguana": None}   # Table 1 (pyserini BM25 top-100)


def prepare_beir(name, k, doc_words):
    t0 = time.time()
    corpus, queries, qrels = load_beir(name)
    doc_ids = list(corpus)
    full_texts = [doc_to_text(corpus[d], None) for d in doc_ids]
    run = bm25_search(doc_ids, full_texts, queries, k=k, drop_self=(name == "arguana"))
    write_trec_run(run, RUNS / name / f"bm25_top{k}.trec", tag="bm25")
    ev = evaluate_run(run, qrels)
    rows = []
    for qid in queries:
        hits = [{"docid": d, "score": s, "rank": r, "text": doc_to_text(corpus[d], doc_words)}
                for r, (d, s) in enumerate(run.get(qid, []), 1)]
        rows.append({"qid": qid, "query": queries[qid], "hits": hits})
    write_jsonl(rows, PROC / name / "candidates.jsonl")
    n_hits = [len(r["hits"]) for r in rows]
    summary = {"dataset": name, "n_docs": len(corpus), "n_queries": len(queries), "k": k, "doc_words": doc_words,
               "nDCG@1": ev["nDCG@1"], "nDCG@5": ev["nDCG@5"], "nDCG@10": ev["nDCG@10"],
               "paper_bm25_ndcg10": PAPER_BM25.get(name), "min_hits": min(n_hits), "mean_hits": sum(n_hits) / len(n_hits),
               "seconds": round(time.time() - t0, 1)}
    jdump({**summary, "per_query_ndcg10": ev["per_query"]["10"]}, RESULTS / f"bm25_{name}.json")
    print(f"[{name}] docs={len(corpus)} queries={len(queries)} BM25 nDCG@10={ev['nDCG@10']*100:.2f} "
          f"(paper {PAPER_BM25.get(name)}) nDCG@1={ev['nDCG@1']*100:.2f} nDCG@5={ev['nDCG@5']*100:.2f} "
          f"min_hits={min(n_hits)} {summary['seconds']}s")
    return summary


def prepare_noveleval():
    queries, qrels, cands = load_noveleval()

    def fill_tail(q, scored, hits):
        # candidates without a BM25 score keep the released order after the scored ones
        ordered = [(d, scored[d]) for d in sorted(scored, key=lambda d: -scored[d])]
        tail = [h["docid"] for h in hits if h["docid"] not in scored]
        return ordered + [(d, -float(i + 1)) for i, d in enumerate(tail)]

    # (a) paper protocol: BM25 index built per question over its own 20 passages (reproduces Table 3's BM25 row)
    run_perq = {}
    for q, hits in cands.items():
        r = bm25_search([h["docid"] for h in hits], [h["text"] for h in hits], {q: queries[q]}, k=len(hits))
        run_perq[q] = fill_tail(q, dict(r.get(q, [])), hits)
    # (b) one index over all 420 passages (corpus-level idf)
    doc_ids = [h["docid"] for hits in cands.values() for h in hits]
    texts = [h["text"] for hits in cands.values() for h in hits]
    run_all = bm25_search(doc_ids, texts, queries, k=len(doc_ids))
    run_corpus = {}
    for q, hits in cands.items():
        own = {h["docid"] for h in hits}
        run_corpus[q] = fill_tail(q, {d: s for d, s in run_all.get(q, []) if d in own}, hits)
    write_trec_run(run_perq, RUNS / "noveleval" / "bm25.trec", tag="bm25_perq")
    write_trec_run(run_corpus, RUNS / "noveleval" / "bm25_corpus.trec", tag="bm25_corpus")
    ev_perq, ev_corpus = evaluate_run(run_perq, qrels), evaluate_run(run_corpus, qrels)
    released = {q: [(h["docid"], float(len(hits) - i)) for i, h in enumerate(hits)] for q, hits in cands.items()}
    ev_rel = evaluate_run(released, qrels)
    rows = [{"qid": q, "query": queries[q], "hits": [{"docid": h["docid"], "rank": h["rank"], "text": h["text"]} for h in hits]}
            for q, hits in cands.items()]
    write_jsonl(rows, PROC / "noveleval" / "candidates.jsonl")
    keys = ("nDCG@1", "nDCG@5", "nDCG@10")
    summary = {"dataset": "noveleval", "n_queries": len(queries), "n_passages": len(doc_ids),
               "bm25": {k: ev_perq[k] for k in keys}, "bm25_protocol": "index per question over its 20 passages",
               "bm25_corpus_index": {k: ev_corpus[k] for k in keys},
               "released_order": {k: ev_rel[k] for k in keys},
               "paper_bm25": {"nDCG@1": 33.33, "nDCG@5": 45.96, "nDCG@10": 55.77},
               "per_query_ndcg10": ev_perq["per_query"]["10"]}
    jdump(summary, RESULTS / "bm25_noveleval.json")
    f = lambda ev: f"{ev['nDCG@1']*100:.2f}/{ev['nDCG@5']*100:.2f}/{ev['nDCG@10']*100:.2f}"
    print(f"[noveleval] BM25 per-question index nDCG@1/5/10 = {f(ev_perq)} (paper 33.33/45.96/55.77); "
          f"420-passage index = {f(ev_corpus)}; released Google order = {f(ev_rel)}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=list(BEIR_SETS))
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--doc_words", type=int, default=DOC_MAX_WORDS)
    ap.add_argument("--skip_noveleval", action="store_true")
    args = ap.parse_args()
    ensure_dirs()
    for s in args.sets:
        prepare_beir(s, args.k, args.doc_words)
    if not args.skip_noveleval:
        prepare_noveleval()
