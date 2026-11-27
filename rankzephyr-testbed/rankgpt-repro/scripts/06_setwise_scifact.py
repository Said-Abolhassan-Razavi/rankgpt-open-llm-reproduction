"""Step 6: SciFact with Flan-T5-large and the llm-rankers pointwise / pairwise / listwise / setwise methods
(Zhuang et al., SIGIR 2024). Traces the cost/quality front: nDCG@10 vs LLM calls, tokens and seconds per query.

Mapping to RankGPT Table 4: pointwise.qlm ~ query generation (QG), pointwise.yes_no ~ relevance generation (RG),
listwise.generation ~ permutation generation (PG).

Usage:
  python scripts/06_setwise_scifact.py --set scifact --hits 50 --limit 100 \
      --methods pointwise.yes_no pointwise.qlm setwise.heapsort listwise.likelihood listwise.generation setwise.bubblesort pairwise.heapsort pairwise.bubblesort
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "llm-rankers"))
from rankrepro.common import RESULTS, ensure_dirs, jdump, jload

CKPT_DIR = ROOT / "cache" / "flant5"   # per-query checkpoints: a run can be stopped and resumed at any time
from rankrepro.data import load_beir, load_candidates
from rankrepro.crossencoder import evaluate_and_save

# per-method settings follow the llm-rankers README / Setwise paper Sec. 4.2
METHODS = {
    "pointwise.yes_no":    dict(cls="pointwise", method="yes_no", query_length=32, passage_length=128, batch_size=32),
    "pointwise.qlm":       dict(cls="pointwise", method="qlm", query_length=32, passage_length=128, batch_size=32),
    "listwise.generation": dict(cls="listwise", scoring="generation", window_size=4, step_size=2, num_repeat=5, query_length=32, passage_length=100),
    "listwise.likelihood": dict(cls="listwise", scoring="likelihood", window_size=4, step_size=2, num_repeat=5, query_length=32, passage_length=100),
    "setwise.heapsort":    dict(cls="setwise", method="heapsort", num_child=3, k=10, query_length=32, passage_length=128),
    "setwise.bubblesort":  dict(cls="setwise", method="bubblesort", num_child=3, k=10, query_length=32, passage_length=128),
    "pairwise.heapsort":   dict(cls="pairwise", method="heapsort", k=10, query_length=32, passage_length=128, batch_size=2),
    "pairwise.bubblesort": dict(cls="pairwise", method="bubblesort", k=10, query_length=32, passage_length=128, batch_size=2),
}


def build_ranker(model, cfg, device):
    c = dict(cfg)
    cls = c.pop("cls")
    c.pop("query_length"); c.pop("passage_length")
    if cls == "pointwise":
        from llmrankers.pointwise import PointwiseLlmRanker
        return PointwiseLlmRanker(model, model, device, **c)
    if cls == "listwise":
        from llmrankers.listwise import ListwiseLlmRanker
        return ListwiseLlmRanker(model, model, device, **c)
    if cls == "setwise":
        from llmrankers.setwise import SetwiseLlmRanker
        return SetwiseLlmRanker(model, model, device, scoring="generation", **c)
    if cls == "pairwise":
        from llmrankers.pairwise import PairwiseLlmRanker
        return PairwiseLlmRanker(model, model, device, **c)
    raise ValueError(cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="scifact")
    ap.add_argument("--hits", type=int, default=50)
    ap.add_argument("--model", default="google/flan-t5-large")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="re-run methods whose result file already exists")
    args = ap.parse_args()
    ensure_dirs()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    import torch
    from llmrankers.rankers import SearchResult

    _, _, qrels = load_beir(args.set)
    items = load_candidates(args.set, hits=args.hits)
    if args.limit:
        items = items[: args.limit]
    qrels = {it["qid"]: qrels[it["qid"]] for it in items}
    out_path = RESULTS / f"setwise_{args.set}.json"

    def method_file(name):
        return RESULTS / f"{args.set}_flant5l_{name.replace('.', '_')}_top{args.hits}.json"

    def rebuild_report():
        """Aggregate from the per-method files, so that several processes (one per method group) never clobber each other."""
        methods = {}
        for name in METHODS:
            f = method_file(name)
            if f.exists():
                r = jload(f)
                methods[name] = {"nDCG@1": r["nDCG@1"], "nDCG@5": r["nDCG@5"], "nDCG@10": r["nDCG@10"], "n_queries": r["n_queries"], **r["extra"]}
        try:
            jdump({"model": args.model, "set": args.set, "hits": args.hits, "methods": methods}, out_path)
        except OSError as e:
            print(f"aggregate write skipped ({e}); it is rebuilt by the next method", flush=True)

    def run_method(name):
        cfg = METHODS[name]
        print(f"\n=== {name} ({cfg}) ===", flush=True)
        ranker = build_ranker(args.model, cfg, args.device)
        run, tot = {}, {"compare": 0, "prompt": 0, "completion": 0}
        ckpt = CKPT_DIR / f"{args.set}_flant5l_{name.replace('.', '_')}_top{args.hits}.jsonl"  # one line per finished query
        done = {}
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["qid"]] = rec
            print(f"  checkpoint: {len(done)} queries already done", flush=True)
        elapsed = 0.0
        for i, it in enumerate(items, 1):
            if it["qid"] in done:
                rec = done[it["qid"]]
            else:
                t1 = time.time()
                query = ranker.truncate(it["query"], cfg["query_length"])
                docs = [SearchResult(docid=h["docid"], score=float(h["score"]), text=ranker.truncate(h["text"], cfg["passage_length"]))
                        for h in it["hits"]]
                res = ranker.rerank(query, docs)
                rec = {"qid": it["qid"], "order": [(d.docid, float(d.score)) for d in res], "compare": ranker.total_compare,
                       "prompt": ranker.total_prompt_tokens, "completion": ranker.total_completion_tokens, "seconds": time.time() - t1}
                with ckpt.open("a", encoding="utf8") as f:
                    f.write(json.dumps(rec) + "\n")
            run[it["qid"]] = [tuple(x) for x in rec["order"]]
            tot["compare"] += rec["compare"]; tot["prompt"] += rec["prompt"]; tot["completion"] += rec["completion"]
            elapsed += rec["seconds"]
            if i % 10 == 0 or i == len(items):
                print(f"  {i}/{len(items)} queries, {elapsed/i:.2f}s/query, {tot['compare']/i:.1f} calls/query", flush=True)
        n = len(items)
        extra = {"method": name, "config": cfg, "limit": args.limit, "avg_inferences": tot["compare"] / n,
                 "avg_prompt_tokens": tot["prompt"] / n, "avg_gen_tokens": tot["completion"] / n,
                 "seconds_per_query": elapsed / n}
        evaluate_and_save(run, qrels, args.set, "flant5l_" + name.replace(".", "_"), args.hits, args.model, extra=extra)
        rebuild_report()
        del ranker
        torch.cuda.empty_cache()

    failed = []
    for name in args.methods:
        if method_file(name).exists() and not args.force:
            print(f"=== {name}: {method_file(name).name} exists, skipped (--force to redo) ===", flush=True)
            continue
        try:
            run_method(name)
        except Exception:  # one broken method must not take the others down (overnight runs)
            import traceback
            traceback.print_exc()
            failed.append(name)
            torch.cuda.empty_cache()
    if failed:
        print(f"FAILED methods: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
