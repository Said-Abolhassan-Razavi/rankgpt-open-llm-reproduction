"""Step 10: how much of each candidate does RankZephyr actually read? (no GPU; uses the per-window logs of step 3)

To fit a window of passages into one 4096-token prompt, every passage of the window is cut to the same word cap
(listwise.fit_to_context, the rank_llm procedure); --passage_words of step 3 adds a fixed cap on top. BM25 and the
cross-encoder read the full 200-word testbed text. This script reports, per dataset and run: the caps that were
used, the share of prompt passages that were cut and the share of the candidates' words that reached the model.

(A split of the queries by "relevant candidate cut or not" is not informative for the main runs: almost every passage
is cut, e.g. only 5 of 300 SciFact queries have all their relevant candidates shown in full. The cost of the cut is
measured by the ablation of PLAN_colab.md instead: same windows with and without the cap.)

Usage: python scripts/10_truncation_analysis.py [--sets scifact nfcorpus arguana] [--tags rankzephyr_w20s10 ...] [--hits N]
  a tag is the run name without dataset and depth, e.g. rankzephyr_w20s10 or rankzephyr_abl_pw100_w10s5
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import RESULTS, jload
from rankrepro.data import load_candidates

DEPTH = {"scifact": 50, "nfcorpus": 50, "arguana": 20}


def analyse(name, tag, hits):
    wpath = RESULTS / f"{name}_{tag}_top{hits}_windows.jsonl"
    rpath = RESULTS / f"{name}_{tag}_top{hits}.json"
    if not wpath.exists() or not rpath.exists():
        return None
    result = jload(rpath)
    fixed = (result.get("extra") or {}).get("passage_words")       # --passage_words of the run, or None
    length = {}                                                     # words of each candidate text given to the prompt builder
    for it in load_candidates(name, hits):
        for h in it["hits"]:
            length[h["docid"]] = len(h["text"].split())
    windows = [json.loads(l) for l in open(wpath, encoding="utf8")]
    shown, caps = [], []
    for w in windows:
        cap = min([c for c in (w.get("words_cap"), fixed) if c], default=None)   # None = the window was not cut
        if cap:
            caps.append(cap)
        shown += [(length[d], cap) for d in w["docids_in"]]
    seen = [min(n, cap) if cap else n for n, cap in shown]
    full = [n for n, _ in shown]
    return {"queries": result["n_queries"], "windows": len(windows), "window_size": max(w["n"] for w in windows),
            "windows_capped_share": round(len(caps) / len(windows), 4),
            "cap_median": median(caps) if caps else None, "cap_min": min(caps) if caps else None, "cap_max": max(caps) if caps else None,
            "passages_cut_share": round(mean(s < n for s, n in zip(seen, full)), 4),
            "candidate_words_mean": round(mean(full), 1), "seen_words_mean": round(mean(seen), 1),
            "words_kept_share": round(sum(seen) / sum(full), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["scifact", "nfcorpus", "arguana"])
    ap.add_argument("--tags", nargs="*", default=["rankzephyr_w20s10"])
    ap.add_argument("--hits", type=int, default=None, help="candidate depth of the runs (default: 50, ArguAna 20)")
    args = ap.parse_args()
    path = RESULTS / "truncation.json"
    out = jload(path) if path.exists() else {}
    for name in args.sets:
        hits = args.hits or DEPTH[name]
        for tag in args.tags:
            r = analyse(name, tag, hits)
            if r is None:
                print(f"[{name}] {tag} top-{hits}: no window log; skipped")
                continue
            caps = f"median {r['cap_median']:.0f}, range {r['cap_min']}-{r['cap_max']}" if r["cap_median"] else "none"
            print(f"[{name}] {tag} top-{hits}: {r['queries']} queries, {r['windows']} windows of {r['window_size']}; word cap per passage: {caps}; "
                  f"{100 * r['passages_cut_share']:.1f}% of the prompt passages were cut; candidates average "
                  f"{r['candidate_words_mean']:.0f} words, the model saw {r['seen_words_mean']:.0f} ({100 * r['words_kept_share']:.1f}% of the words)")
            out.setdefault(name, {})[f"{tag}_top{hits}"] = r
    json.dump(out, open(path, "w", encoding="utf8"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
