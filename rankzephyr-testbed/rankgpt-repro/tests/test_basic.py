"""CPU-only checks of parsing and evaluation (python tests/test_basic.py)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.listwise import parse_permutation, build_messages, clean_passage
from rankrepro.evaluate import ndcg_per_query, paired_ttest, bootstrap_ci, evaluate_run

# parsing: duplicates, out of range, missing
perm, st = parse_permutation("[3] > [1] > [3] > [25] > [2]", 5)
assert perm == [2, 0, 1, 3, 4], perm
assert st["duplicates"] == 1 and st["out_of_range"] == 1 and st["missing"] == 2 and st["well_formed"], st
perm, st = parse_permutation("[2] > [1]", 2)
assert perm == [1, 0] and st["well_formed"] and st["missing"] == 0
perm, st = parse_permutation("None of the passages is relevant.", 3)
assert perm == [0, 1, 2] and st["empty"] and st["missing"] == 3
perm, st = parse_permutation("2 > 3 > 1", 3)          # digit fallback
assert perm == [1, 2, 0], perm
assert clean_passage("see [12] and  [a]  Title: Content: x", 3) == "see (12) and"

# nDCG: trec_eval definition (linear gain)
run = {"q1": [("a", 3.0), ("b", 2.0), ("c", 1.0)]}
qrels = {"q1": {"b": 2, "c": 1, "d": 1}}
dcg = 2 / math.log2(3) + 1 / math.log2(4)
idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
assert abs(ndcg_per_query(run, qrels, 10)["q1"] - dcg / idcg) < 1e-9
ev = evaluate_run(run, qrels, use_pytrec=False)
assert abs(ev["nDCG@10"] - dcg / idcg) < 1e-9 and ev["nDCG@1"] == 0.0
try:
    import pytrec_eval  # noqa
    ev2 = evaluate_run(run, qrels, use_pytrec=True)
    assert abs(ev2["nDCG@10"] - ev["nDCG@10"]) < 1e-6, (ev2, ev)
    print("pytrec_eval agrees with own nDCG")
except ImportError:
    print("pytrec_eval not installed here; skipped cross-check")

a = {str(i): 0.5 + 0.01 * i for i in range(30)}
b = {str(i): 0.5 for i in range(30)}
d, t, p = paired_ttest(a, b)
m, lo, hi = bootstrap_ci(a, b, n_boot=2000)
assert d > 0 and p < 0.01 and lo <= m <= hi, (d, t, p, lo, hi)

msgs = build_messages("q", ["p1", "p2"], "zephyr")
assert msgs[0]["role"] == "system" and "[1] p1\n[2] p2\n" in msgs[1]["content"]
msgs = build_messages("q", ["p1", "p2"], "rankgpt")
assert len(msgs) == 3 + 4 + 1 and msgs[-1]["role"] == "user"
print("all basic tests passed")

# sliding windows with a fake LLM that reverses every window
from rankrepro.listwise import sliding_window_rerank
class FakeLLM:
    name = "fake"
    def render(self, messages): return messages[-1]["content"]
    def count_tokens(self, text): return len(text.split())
    def generate(self, messages, max_new_tokens=0):
        n = messages[-1]["content"].count("\n[") + 1
        return {"text": " > ".join(f"[{i}]" for i in range(n, 0, -1)), "prompt_tokens": 1, "gen_tokens": 1, "seconds": 0.0, "prompt": ""}
for n, expect_windows in [(50, [(30, 50), (20, 40), (10, 30), (0, 20)]), (25, [(5, 25), (0, 20)]), (15, [(0, 15)]), (1, []), (100, [(80, 100), (70, 90), (60, 80), (50, 70), (40, 60), (30, 50), (20, 40), (10, 30), (0, 20)])]:
    hits = [{"docid": str(i), "text": f"t{i}"} for i in range(n)]
    out, logs = sliding_window_rerank(FakeLLM(), "q", hits, window=20, step=10, style="plain")
    assert [(l["start"], l["end"]) for l in logs] == expect_windows, (n, [(l["start"], l["end"]) for l in logs])
    assert sorted(h["docid"] for h in out) == sorted(h["docid"] for h in hits)
hits = [{"docid": str(i), "text": f"t{i}"} for i in range(50)]
out, logs = sliding_window_rerank(FakeLLM(), "q", hits, window=20, step=10, style="plain")
assert [h["docid"] for h in out[:3]] == ["40", "41", "42"], [h["docid"] for h in out[:5]]   # deterministic composition of reversed windows
print("sliding window tests passed")
