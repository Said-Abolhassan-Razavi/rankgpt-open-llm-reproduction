"""Step 5: permutation distillation (Table 7 at small scale).

Trains a MiniLM-L6 cross-encoder with RankNet from (a) the released ChatGPT permutations of 10K MS MARCO queries
(--teacher chatgpt) or (b) the MS MARCO labels of the same queries (--teacher marco), then evaluates the student on
the BM25 candidates of the BEIR sets and on NovelEval.

Usage:
  python scripts/05_distill.py --teacher chatgpt
  python scripts/05_distill.py --teacher marco --label_mode binary
  python scripts/05_distill.py --teacher chatgpt --n_queries 1000      # scaling point (Figure 4)
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import BEIR_SETS, MODELS, RESULTS, ensure_dirs, jdump
from rankrepro.data import load_marco10k, load_beir, load_candidates, load_noveleval
from rankrepro.distill import build_examples, train_student
from rankrepro.crossencoder import CrossEncoderScorer, rerank_items, evaluate_and_save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="chatgpt", choices=["chatgpt", "marco"])
    ap.add_argument("--label_mode", default="binary", choices=["binary", "bm25chain"], help="only for --teacher marco")
    ap.add_argument("--student", default="nreimers/MiniLM-L6-H384-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_queries", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--n_queries", type=int, default=None, help="use a random subset of the 10K queries")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--eval_sets", nargs="*", default=list(BEIR_SETS))
    ap.add_argument("--hits", nargs="*", type=int, default=[50])
    ap.add_argument("--skip_train", action="store_true", help="only evaluate models/<tag>")
    args = ap.parse_args()
    ensure_dirs()

    tag = args.tag or ("minilm_" + args.teacher + (f"_{args.label_mode}" if args.teacher == "marco" else "")
                       + (f"_{args.n_queries}q" if args.n_queries else ""))
    save_dir = MODELS / tag
    info = {"tag": tag, "teacher": args.teacher, "label_mode": args.label_mode, "student": args.student,
            "epochs": args.epochs, "lr": args.lr, "batch_queries": args.batch_queries, "grad_accum": args.grad_accum,
            "max_length": args.max_length, "n_queries": args.n_queries, "seed": args.seed}

    if not args.skip_train:
        records, perms = load_marco10k()
        examples, stats = build_examples(records, perms, teacher=args.teacher, label_mode=args.label_mode)
        if args.n_queries:
            random.Random(args.seed).shuffle(examples)
            examples = examples[: args.n_queries]
        print(f"[{tag}] {len(examples)} training queries; teacher stats: {stats}")
        t0 = time.time()
        _, _, history = train_student(args.student, examples, save_dir, epochs=args.epochs, lr=args.lr,
                                      batch_queries=args.batch_queries, grad_accum=args.grad_accum,
                                      max_length=args.max_length, seed=args.seed)
        info.update(train_seconds=time.time() - t0, teacher_stats=stats, history=history, n_examples=len(examples))
        print(f"[{tag}] trained in {info['train_seconds']:.0f}s, saved to {save_dir}")

    scorer = CrossEncoderScorer(save_dir, max_length=512)
    evals = {}
    for name in args.eval_sets:
        _, _, qrels = load_beir(name)
        items = load_candidates(name)
        for h in args.hits:
            run, spq = rerank_items(scorer, items, h)
            out = evaluate_and_save(run, qrels, name, tag, h, str(save_dir), extra={"seconds_per_query": spq})
            evals[f"{name}_top{h}"] = {k: out[k] for k in ("nDCG@1", "nDCG@5", "nDCG@10")}
    queries, qrels, cands = load_noveleval()
    items = [{"qid": q, "query": queries[q], "hits": cands[q]} for q in queries]
    run, spq = rerank_items(scorer, items, 20)
    out = evaluate_and_save(run, qrels, "noveleval", tag, 20, str(save_dir), extra={"seconds_per_query": spq})
    evals["noveleval"] = {k: out[k] for k in ("nDCG@1", "nDCG@5", "nDCG@10")}
    info["evals"] = evals
    jdump(info, RESULTS / f"distill_{tag}.json")


if __name__ == "__main__":
    main()
