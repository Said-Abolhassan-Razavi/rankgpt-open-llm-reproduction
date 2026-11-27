"""Step 9: demo queries for the course session — BM25 top-5 vs cross-encoder top-5 vs RankZephyr top-5, with the raw
permutation the model produced for the top window. Picks, per dataset, the query where RankZephyr gains most over both BM25 and the cross-encoder
(and optionally the one where it loses most), among queries present in the RankZephyr run.

Usage: python scripts/09_demo.py [--sets scifact nfcorpus arguana] [--tag rankzephyr_w20s10] [--worst] [--out docs/demo_queries.md]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import RUNS, RESULTS, ROOT, jload
from rankrepro.bm25 import read_trec_run
from rankrepro.data import load_beir, load_candidates

DEPTH = {"scifact": 50, "nfcorpus": 50, "arguana": 20}


def top5(run_q):
    """First five docids of one query's run, whatever read_trec_run returns (dict docid->score, list of docids, or list of (docid, score))."""
    if isinstance(run_q, dict):
        return [d for d, _ in sorted(run_q.items(), key=lambda x: -x[1])[:5]]
    run_q = list(run_q)
    if run_q and isinstance(run_q[0], (tuple, list)):
        return [d for d, _ in sorted(run_q, key=lambda x: -x[1])[:5]]
    return run_q[:5]


def label(docid, corpus, qrels_q, n=70):
    title = corpus.get(docid, {}).get("title") or corpus.get(docid, {}).get("text", "")
    title = " ".join(title.split())
    mark = "★" if qrels_q.get(docid, 0) > 0 else "·"
    return f"{mark} {title[:n]}{'…' if len(title) > n else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["scifact", "nfcorpus", "arguana"])
    ap.add_argument("--tag", default="rankzephyr_w20s10")
    ap.add_argument("--worst", action="store_true", help="also show the query where RankZephyr loses most vs BM25")
    ap.add_argument("--qid", nargs="*", default=None, help="show these query ids instead of the automatic picks")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo_queries.md"))
    args = ap.parse_args()
    lines = ["# Demo queries (BM25 top-5 vs cross-encoder top-5 vs RankZephyr top-5)\n",
             "★ = relevant in the qrels. Candidates: course-testbed BM25 (title + abstract, 200 words). "
             "RankZephyr-7B 4-bit, sliding window 20/10; the raw output shown is the final (top) window.\n"]
    for name in args.sets:
        hits = DEPTH[name]
        rz_path = RUNS / name / f"{args.tag}_top{hits}.trec"
        if not rz_path.exists():
            print(f"[{name}] no run {rz_path.name}; skipped")
            continue
        corpus, queries, qrels = load_beir(name)
        items = {it["qid"]: it for it in load_candidates(name, hits)}
        rz = read_trec_run(rz_path)
        ce = read_trec_run(RUNS / name / "ce_minilm_top50.trec")
        pq_rz = jload(RESULTS / f"{name}_{args.tag}_top{hits}.json")["per_query_ndcg10"]
        pq_bm = jload(RESULTS / f"bm25_{name}.json")["per_query_ndcg10"]
        pq_ce = jload(RESULTS / f"{name}_ce_minilm_top50.json")["per_query_ndcg10"]
        windows = {}
        wpath = RESULTS / f"{name}_{args.tag}_top{hits}_windows.jsonl"
        if wpath.exists():
            for line in open(wpath, encoding="utf8"):
                w = json.loads(line)
                if w.get("start") == 0:
                    windows[w["qid"]] = w
        common = [q for q in rz if q in pq_rz and q in pq_bm]
        gain = lambda q: min(pq_rz[q] - pq_bm[q], pq_rz[q] - pq_ce.get(q, 0.0))   # beats both baselines
        picks = [("largest gain over both BM25 and the cross-encoder", max(common, key=gain))]
        if args.worst:
            picks.append(("largest loss vs BM25", min(common, key=lambda q: pq_rz[q] - pq_bm[q])))
        if args.qid:
            picks = [("chosen", q) for q in args.qid if q in rz]
        for why, q in picks:
            it = items[q]
            lines.append(f"\n## {name} — query {q} ({why})\n")
            lines.append(f"**Query:** {queries.get(q, it['query'])}\n")
            lines.append(f"nDCG@10: BM25 {pq_bm[q]*100:.1f} · cross-encoder {pq_ce.get(q, float('nan'))*100:.1f} · RankZephyr {pq_rz[q]*100:.1f}\n")
            bm = [h["docid"] for h in it["hits"][:5]]
            c5 = top5(ce[q]) if q in ce else ["-"] * 5
            r5 = top5(rz[q])
            lines.append("| rank | BM25 | cross-encoder | RankZephyr |")
            lines.append("|---|---|---|---|")
            for i in range(5):
                lines.append(f"| {i+1} | {label(bm[i], corpus, qrels[q])} | {label(c5[i], corpus, qrels[q]) if c5[i] != '-' else '-'} | {label(r5[i], corpus, qrels[q])} |")
            w = windows.get(q)
            if w:
                ids = w["docids_in"]
                rel = [i + 1 for i, d in enumerate(ids) if qrels[q].get(d, 0) > 0]
                lines.append(f"\nTop window (passages 1–{w['n']}, {w['prompt_tokens']} prompt tokens, {w['seconds']:.1f} s; relevant passages: {rel}):\n")
                lines.append(f"```\n{w['response']}\n```")
                lines.append(f"Parsed: {w['stats']['n_ids']} ids, {w['stats']['missing']} missing, {w['stats']['duplicates']} duplicates.\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("written", out)


if __name__ == "__main__":
    main()
