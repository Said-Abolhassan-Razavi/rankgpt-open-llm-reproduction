"""Merge window caches produced elsewhere (e.g. Colab shards) into the local cache files.

Usage: python scripts/merge_caches.py path/to/other/cache/listwise/*.jsonl [--into TAG]
  --into TAG   write into cache/listwise/<TAG>_<set>.jsonl instead of a file of the same name
               (for shards that ran under different tags, e.g. rankzephyr_a_scifact.jsonl -> rankzephyr_scifact.jsonl)
Entries are keyed by a hash of (model|quant|style, prompt); duplicates are skipped.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rankrepro.common import CACHE


def main(patterns, into=None):
    for pat in patterns:
        for src in glob.glob(pat):
            src = Path(src)
            name = f"{into}_{src.stem.rsplit('_', 1)[-1]}.jsonl" if into else src.name
            dst = CACHE / "listwise" / name
            if dst.resolve() == src.resolve():
                continue
            have = set()
            if dst.exists():
                with open(dst, encoding="utf8") as f:
                    for line in f:
                        try:
                            have.add(json.loads(line)["key"])
                        except (json.JSONDecodeError, KeyError):
                            pass
            added = 0
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(src, encoding="utf8") as f, open(dst, "a", encoding="utf8") as out:
                for line in f:
                    try:
                        key = json.loads(line)["key"]
                    except (json.JSONDecodeError, KeyError):
                        continue
                    if key not in have:
                        out.write(line if line.endswith("\n") else line + "\n")
                        have.add(key)
                        added += 1
            print(f"{src} -> {dst}: +{added} windows (now {len(have)})")


if __name__ == "__main__":
    argv = sys.argv[1:]
    into = None
    if "--into" in argv:
        i = argv.index("--into")
        into = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    main(argv, into)
