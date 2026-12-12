"""Quick health check of everything generated so far.

  python src/inspect_data.py               # all of data/
  python src/inspect_data.py --show 2      # also print 2 random answers per model

Flags the problems that would quietly ruin the dataset: truncated answers
(hit max_tokens), empty or tiny answers, leftover <think> blocks, and
duplicate answers.
"""
import argparse
import glob
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl, word_count  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.jsonl"), recursive=True))
    files = [f for f in files if os.path.basename(f) != "prompts.jsonl"]
    by_label = defaultdict(list)
    for f in files:
        for r in read_jsonl(f):
            key = r["model_label"] + (f" [{r['app']}]" if r.get("app") else "")
            by_label[key].append(r)

    header = f"{'model':34s} {'n':>5s} {'words(med)':>10s} {'trunc%':>7s} {'tiny':>5s} {'think':>6s} {'dupes':>6s}"
    print(header)
    print("-" * len(header))
    for label, rows in sorted(by_label.items()):
        wc = [word_count(r["text"]) for r in rows]
        trunc = sum(r.get("finish_reason") in ("length", "MAX_TOKENS", "FinishReason.MAX_TOKENS") for r in rows)
        tiny = sum(w < 20 for w in wc)
        think = sum("<think>" in r["text"] for r in rows)
        dupes = len(rows) - len({r["text"] for r in rows})
        flag = "  <-- check" if trunc / len(rows) > 0.10 or tiny or think or dupes else ""
        print(f"{label:34s} {len(rows):5d} {statistics.median(wc):10.0f} {100 * trunc / len(rows):6.1f}% "
              f"{tiny:5d} {think:6d} {dupes:6d}{flag}")

    if args.show:
        rng = random.Random(0)
        for label, rows in sorted(by_label.items()):
            print(f"\n===== {label} =====")
            for r in rng.sample(rows, min(args.show, len(rows))):
                print(f"--- {r['prompt_id']}\n{r['text'][:700]}\n")


if __name__ == "__main__":
    main()
