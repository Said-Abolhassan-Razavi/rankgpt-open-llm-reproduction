"""Step 11: paired comparison of several runs of one dataset (no GPU), e.g. the truncation ablation of PLAN_colab.md.

Reads results/<set>_<run>.json for every --runs entry (run = <tag>_w<W>s<S>_top<N>, the name step 3 writes) and prints
  - one row per run: queries, nDCG@10, window setting, prompt size, seconds per query, and the paired difference to
    BM25 and to the cross-encoder;
  - every pairwise difference between the runs on their common queries (paired t-test, 10,000-sample bootstrap CI).
Differences are in nDCG@10 points (x100).

Usage:
  python scripts/11_compare_runs.py --set scifact --labels A B C \
      --runs rankzephyr_w20s10_top50 rankzephyr_abl_w10s5_top50 rankzephyr_abl_pw100_w10s5_top50
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import RESULTS, jdump, jload
from rankrepro.evaluate import compare


def fmt(c):
    return f"{100 * c['mean_diff']:+.2f} [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}], p={c['p']:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--ce", default="ce_minilm_top100", help="cross-encoder run used as reference (top100 = the testbed's ce)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default=None, help="markdown file (default: results/compare_<set>.md)")
    args = ap.parse_args()
    labels = args.labels or args.runs
    assert len(labels) == len(args.runs), "one label per run"

    runs = {}
    for label, run in zip(labels, args.runs):
        path = RESULTS / f"{args.set}_{run}.json"
        if not path.exists():
            print(f"[{label}] {path.name} not found; skipped")
            continue
        runs[label] = jload(path)
    if not runs:
        sys.exit("no run found")
    refs = {"BM25": jload(RESULTS / f"bm25_{args.set}.json")["per_query_ndcg10"],
            "ce": jload(RESULTS / f"{args.set}_{args.ce}.json")["per_query_ndcg10"]}
    common = set.intersection(*(set(r["per_query_ndcg10"]) for r in runs.values()))
    sizes = {label: r["n_queries"] for label, r in runs.items()}
    lines = [f"# {args.set}: paired comparison of {', '.join(runs)}", ""]
    if len(set(sizes.values())) > 1 or len(common) < max(sizes.values()):
        lines += [f"**Partial runs**: {sizes}; pairwise differences use the {len(common)} common queries.", ""]

    lines += ["| run | name | queries | nDCG@10 | window / step | passage words | windows / query | prompt tokens | s / query | vs BM25 | vs ce |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {"dataset": args.set, "runs": {}, "pairs": []}
    for (label, r), run in zip(runs.items(), [x for l, x in zip(labels, args.runs) if l in runs]):
        e, pq = r.get("extra") or {}, r["per_query_ndcg10"]
        vs = {k: compare(pq, ref, label, k, args.n_boot) for k, ref in refs.items()}
        wpq = e["windows"] / r["n_queries"] if e.get("windows") else float("nan")
        lines.append(f"| {label} | {run} | {r['n_queries']} | {100 * r['nDCG@10']:.2f} | {e.get('window', '-')} / {e.get('step', '-')} | "
                     f"{e.get('passage_words') or 'fitted to context'} | {wpq:.1f} | {e.get('avg_prompt_tokens', 0):.0f} | "
                     f"{e.get('seconds_per_query', 0):.1f} | {fmt(vs['BM25'])} | {fmt(vs['ce'])} |")
        out["runs"][label] = {"run": run, "n_queries": r["n_queries"], "nDCG@10": r["nDCG@10"], "vs": vs,
                              "extra": {k: e.get(k) for k in ("window", "step", "passage_words", "windows", "avg_prompt_tokens", "seconds_per_query", "quant")}}

    lines += ["", f"| difference | queries | nDCG@10 points [95% CI], p |", "|---|---|---|"]
    for a, b in combinations(list(runs)[::-1], 2):          # later runs minus earlier ones: C - B, C - A, B - A
        c = compare(runs[a]["per_query_ndcg10"], runs[b]["per_query_ndcg10"], a, b, args.n_boot)
        lines.append(f"| {a} − {b} | {c['n']} | {fmt(c)} |")
        out["pairs"].append(c)
    quants = {label: (r.get("extra") or {}).get("quant") for label, r in runs.items()}
    if len(set(quants.values())) > 1:
        lines += ["", f"**Mixed quantisation** {quants}: a difference between runs with different quantisation is not a clean comparison."]

    text = "\n".join(lines) + "\n"
    print(text)
    path = Path(args.out) if args.out else RESULTS / f"compare_{args.set}.md"
    path.write_text(text, encoding="utf8")
    jdump(out, path.with_suffix(".json"))
    print("wrote", path, "and", path.with_suffix(".json").name)


if __name__ == "__main__":
    main()
