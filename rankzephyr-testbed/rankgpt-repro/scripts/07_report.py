"""Step 7: aggregate every results/*.json into results/summary.md with paired t-tests and bootstrap CIs.

Usage: python scripts/07_report.py [--baseline ce_minilm] [--hits 50] [--n_boot 10000]
"""
import argparse
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import RESULTS, BEIR_SETS, jload
from rankrepro.evaluate import compare


def pct(x):
    return f"{x*100:.2f}" if isinstance(x, (int, float)) else "-"


def load_rerank_results():
    """{dataset: {tag_topN: result}} from results/<dataset>_<tag>_top<N>.json."""
    out = defaultdict(dict)
    for path in glob.glob(str(RESULTS / "*_top*.json")):
        name = Path(path).stem
        m = re.match(r"^(scifact|nfcorpus|arguana|noveleval)_(.+)_top(\d+)$", name)
        if not m or name.endswith("_windows"):
            continue
        r = jload(path)
        out[m.group(1)][f"{m.group(2)}_top{m.group(3)}"] = r
    return out


def beir_tables(results, baseline, n_boot):
    lines = []
    for ds in BEIR_SETS:
        rows = results.get(ds, {})
        bm25_path = RESULTS / f"bm25_{ds}.json"
        bm25 = jload(bm25_path) if bm25_path.exists() else None
        if not rows and not bm25:
            continue
        lines.append(f"\n### {ds}\n")
        lines.append("| method | hits | n | nDCG@1 | nDCG@5 | nDCG@10 | vs BM25 (Δ, p, 95% CI) | vs baseline (Δ, p, 95% CI) | s/query | well-formed | windows w/ missing |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        if bm25:
            lines.append(f"| BM25 (full) | 100 | {bm25['n_queries']} | {pct(bm25['nDCG@1'])} | {pct(bm25['nDCG@5'])} | {pct(bm25['nDCG@10'])} | - | - | - | - | - |")
        base_key = next((k for k in rows if k.startswith(baseline + "_top")), None)
        for key in sorted(rows):
            r = rows[key]
            pq = r["per_query_ndcg10"]
            vs_bm25 = vs_base = "-"
            if bm25:
                c = compare(pq, bm25["per_query_ndcg10"], key, "bm25", n_boot)
                vs_bm25 = f"{c['mean_diff']*100:+.2f}, p={c['p']:.3g}, [{c['ci95'][0]*100:+.2f}, {c['ci95'][1]*100:+.2f}] (n={c['n']})"
            if base_key and key != base_key:
                c = compare(pq, rows[base_key]["per_query_ndcg10"], key, base_key, n_boot)
                vs_base = f"{c['mean_diff']*100:+.2f}, p={c['p']:.3g}, [{c['ci95'][0]*100:+.2f}, {c['ci95'][1]*100:+.2f}] (n={c['n']})"
            ex = r.get("extra", {})
            lines.append(f"| {r['tag']} | {r['hits']} | {r['n_queries']} | {pct(r['nDCG@1'])} | {pct(r['nDCG@5'])} | {pct(r['nDCG@10'])} | {vs_bm25} | {vs_base} | "
                         f"{ex.get('seconds_per_query', float('nan')):.2f} | {pct(ex.get('well_formed_rate')) if 'well_formed_rate' in ex else '-'} | "
                         f"{pct(ex.get('windows_with_missing')) if 'windows_with_missing' in ex else '-'} |")
    return lines


def noveleval_table(results):
    lines = ["\n### NovelEval (21 questions x 20 passages)\n",
             "| method | input order | nDCG@1 | nDCG@5 | nDCG@10 | well-formed | missing ids | note |", "|---|---|---|---|---|---|---|---|"]
    paper = {"BM25 (paper)": (33.33, 45.96, 55.77), "monoT5-3B (paper)": (83.33, 78.38, 84.62),
             "gpt-3.5-turbo (paper)": (76.19, 74.15, 75.71), "gpt-4 (paper)": (85.71, 87.49, 90.45),
             "RankZephyr (RankZephyr paper)": (92.86, 86.15, 89.34)}
    for k, (a, b, c) in paper.items():
        lines.append(f"| {k} | shuffled | {a:.2f} | {b:.2f} | {c:.2f} | - | - | reference |")
    p = RESULTS / "bm25_noveleval.json"
    if p.exists():
        r = jload(p)
        lines.append(f"| BM25 (ours, index per question, as in the paper) | - | {pct(r['bm25']['nDCG@1'])} | {pct(r['bm25']['nDCG@5'])} | {pct(r['bm25']['nDCG@10'])} | - | - | |")
        lines.append(f"| released Google order | - | {pct(r['released_order']['nDCG@1'])} | {pct(r['released_order']['nDCG@5'])} | {pct(r['released_order']['nDCG@10'])} | - | - | |")
    for key, r in sorted(results.get("noveleval", {}).items()):
        lines.append(f"| {r['tag']} | any (pointwise) | {pct(r['nDCG@1'])} | {pct(r['nDCG@5'])} | {pct(r['nDCG@10'])} | - | - | cross-encoder |")
    for path in sorted(glob.glob(str(RESULTS / "noveleval_*.json"))):
        if "_top" in Path(path).stem or Path(path).stem.endswith("_windows") or Path(path).stem == "bm25_noveleval":
            continue
        r = jload(path)
        if "orders" not in r:
            continue
        tag = Path(path).stem.replace("noveleval_", "")
        for order, o in r["orders"].items():
            for run in o["runs"]:
                seed = f"seed {run['seed']}" if run.get("seed") is not None else ""
                lines.append(f"| {tag} | {order} {seed} | {pct(run['nDCG@1'])} | {pct(run['nDCG@5'])} | {pct(run['nDCG@10'])} | "
                             f"{pct(run.get('well_formed_rate'))} | {run.get('missing_ids_total', '-')} | {r.get('quant', '')} |")
            a = o["aggregate"]
            if len(o["runs"]) > 1:
                lines.append(f"| **{tag}** | **{order} mean ± std** | {pct(a['nDCG@1']['mean'])} ± {pct(a['nDCG@1']['std'])} | "
                             f"{pct(a['nDCG@5']['mean'])} ± {pct(a['nDCG@5']['std'])} | {pct(a['nDCG@10']['mean'])} ± {pct(a['nDCG@10']['std'])} | | | |")
    return lines


METHOD_ORDER = ["pointwise.yes_no", "pointwise.qlm", "listwise.likelihood", "listwise.generation",
                "setwise.heapsort", "setwise.bubblesort", "pairwise.heapsort", "pairwise.bubblesort"]


def setwise_table():
    """Cost/quality rows from results/<set>_flant5l_<method>_top<N>.json (each process of step 6 writes its own files)."""
    rows = []
    for path in glob.glob(str(RESULTS / "*_flant5l_*_top*.json")):
        r = jload(path)
        ex = r.get("extra", {})
        if "method" in ex:
            rows.append((r["dataset"], r["hits"], r["model"], ex["method"], r, ex))
    if not rows:
        return []
    lines = []
    groups = sorted({(d, h, m) for d, h, m, *_ in rows})
    for ds, hits, model in groups:
        lines += [f"\n### {ds}: prompting paradigms with {model} (top-{hits})\n",
                  "| method | nDCG@1 | nDCG@5 | nDCG@10 | #LLM calls/query | prompt tokens/query | gen tokens/query | s/query | n |",
                  "|---|---|---|---|---|---|---|---|---|"]
        sel = [x for x in rows if x[:3] == (ds, hits, model)]
        sel.sort(key=lambda x: METHOD_ORDER.index(x[3]) if x[3] in METHOD_ORDER else 99)
        for _, _, _, name, r, ex in sel:
            lines.append(f"| {name} | {pct(r['nDCG@1'])} | {pct(r['nDCG@5'])} | {pct(r['nDCG@10'])} | {ex['avg_inferences']:.1f} | "
                         f"{ex['avg_prompt_tokens']:.0f} | {ex['avg_gen_tokens']:.1f} | {ex['seconds_per_query']:.2f} | {r['n_queries']} |")
    return lines


def distill_table():
    paths = sorted(glob.glob(str(RESULTS / "distill_*.json")))
    if not paths:
        return []
    lines = ["\n### Distilled MiniLM-L6 students (RankNet)\n", "| student | teacher | n train q | epochs | train s | " +
             " | ".join(f"{k}" for k in ("scifact_top50", "nfcorpus_top50", "arguana_top50", "noveleval")) + " (nDCG@10) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p in paths:
        r = jload(p)
        ev = r.get("evals", {})
        cells = " | ".join(pct(ev.get(k, {}).get("nDCG@10")) for k in ("scifact_top50", "nfcorpus_top50", "arguana_top50", "noveleval"))
        lines.append(f"| {r['tag']} | {r['teacher']}{'/' + r['label_mode'] if r['teacher']=='marco' else ''} | {r.get('n_examples', r.get('n_queries') or 10000)} | {r['epochs']} | {r.get('train_seconds', float('nan')):.0f} | {cells} |")
    return lines


def testbed_table():
    paths = sorted(glob.glob(str(RESULTS / "testbed_*.json")))
    if not paths:
        return []
    lines = ["\n### Shared testbed scoring (`testbed.py score --against ce`, BM25 top-100 candidates, all queries)\n",
             "| method | dataset | nDCG@10 | Recall@100 | ce nDCG@10 | Δ vs ce | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
    for p in paths:
        r = jload(p)
        for ds, d in r.get("datasets", {}).items():
            c = d["ndcg10_vs_baseline"]
            lines.append(f"| {r['method']} | {ds} | {d['ndcg10']:.3f} | {d['recall100']:.3f} | {d['baseline']['ndcg10']:.3f} | "
                         f"{c['delta']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {c['p']:.3g} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="ce_minilm")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    results = load_rerank_results()
    lines = ["# Results summary (auto-generated by scripts/07_report.py)\n",
             f"Baseline for the paired tests: `{args.baseline}` (same candidates). Δ in nDCG@10 points; p from a paired t-test; CI from a {args.n_boot}-sample percentile bootstrap.\n",
             "Candidates: the course testbed's BM25 (k1=1.2, b=0.75), documents = title + abstract, first 200 words; ArguAna without the query's own document.\n"]
    lines += testbed_table()
    lines += beir_tables(results, args.baseline, args.n_boot)
    lines += noveleval_table(results)
    lines += distill_table()
    lines += setwise_table()
    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
