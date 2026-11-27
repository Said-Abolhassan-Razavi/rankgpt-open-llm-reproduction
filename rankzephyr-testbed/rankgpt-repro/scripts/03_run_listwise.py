"""Step 3: listwise LLM re-ranking (RankGPT permutation generation, sliding windows) over the BM25 candidates.

Every window's raw output is cached in cache/listwise/<tag>.jsonl, so the script can be interrupted and resumed,
and every ranking can be audited. Partial run files are written every --save_every queries.

Usage:
  python scripts/03_run_listwise.py --set scifact --hits 50 --window 20 --step 10 \
      --model castorini/rank_zephyr_7b_v1_full --quant 4bit --style zephyr --tag rankzephyr [--limit 50]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import CACHE, RESULTS, ensure_dirs, write_jsonl
from rankrepro.data import load_beir, load_candidates
from rankrepro.listwise import WindowCache, sliding_window_rerank, summarize_logs
from rankrepro.crossencoder import evaluate_and_save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--hits", type=int, default=50)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--model", default="castorini/rank_zephyr_7b_v1_full")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--style", default="zephyr", choices=["zephyr", "rankgpt", "plain"])
    ap.add_argument("--passage_words", type=int, default=None, help="extra truncation inside the prompt (candidates are already 200 words)")
    ap.add_argument("--context_limit", type=int, default=4096, help="passages are shortened so that each prompt fits (RankZephyr: 4096); 0 = no limit")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tag", default="rankzephyr")
    ap.add_argument("--device_map", default="cuda", help="cuda = everything on GPU 0; auto = let accelerate decide")
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--cache_only", action="store_true", help="never run the model: stop if a window is not in the cache")
    args = ap.parse_args()
    ensure_dirs()

    from rankrepro.llm_backend import HFChatLLM
    _, _, qrels = load_beir(args.set)
    items = load_candidates(args.set, hits=args.hits)
    items = items[args.offset: (args.offset + args.limit) if args.limit else None]
    qrels = {it["qid"]: qrels[it["qid"]] for it in items}
    tag = f"{args.tag}_w{args.window}s{args.step}"
    cache = WindowCache(CACHE / "listwise" / f"{args.tag}_{args.set}.jsonl")
    print(f"[{args.set}] {len(items)} queries, top-{args.hits}, window {args.window} step {args.step}; cache has {len(cache.mem)} windows")

    llm = HFChatLLM(args.model, quant=args.quant, dtype=args.dtype,
                    device_map=({"": 0} if args.device_map == "cuda" else "auto"))
    print("tokenizer ready; model weights load on the first uncached window", flush=True)
    if args.cache_only:
        def _no_generate(*a, **k):
            sys.exit("--cache_only: a window is not in the cache (the prompt differs from the cached run, or the run is incomplete)")
        llm.generate = _no_generate

    run, all_logs, t0 = {}, [], time.time()
    for i, it in enumerate(items, 1):
        new_hits, logs = sliding_window_rerank(llm, it["query"], it["hits"], window=args.window, step=args.step,
                                               style=args.style, passage_words=args.passage_words, cache=cache,
                                               model_tag=f"{args.model}|{args.quant}|{args.style}", context_limit=args.context_limit or None)
        n = len(new_hits)
        run[it["qid"]] = [(h["docid"], float(n - r)) for r, h in enumerate(new_hits)]
        for lg in logs:
            lg["qid"] = it["qid"]
        all_logs += logs
        if i % args.save_every == 0 or i == len(items):
            s = summarize_logs(all_logs)
            print(f"  {i}/{len(items)} queries, {s['windows']} windows ({s['windows_cached']} cached), "
                  f"well-formed {s['well_formed_rate']*100:.1f}%, windows with missing ids {s['windows_with_missing']*100:.1f}%, "
                  f"{(time.time()-t0)/i:.1f}s/query, last window {s['avg_seconds_uncached'] or 0:.1f}s", flush=True)
    extra = {"model": args.model, "quant": args.quant, "style": args.style, "window": args.window, "step": args.step,
             "passage_words": args.passage_words, "context_limit": args.context_limit, "limit": args.limit, "offset": args.offset,
             "seconds_per_query": (time.time() - t0) / len(items), **summarize_logs(all_logs)}
    evaluate_and_save(run, qrels, args.set, tag, args.hits, args.model, extra=extra)
    write_jsonl(all_logs, RESULTS / f"{args.set}_{tag}_top{args.hits}_windows.jsonl")


if __name__ == "__main__":
    main()
