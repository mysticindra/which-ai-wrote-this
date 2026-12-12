"""Build the shared prompt set and the human-written class.

Source: databricks/databricks-dolly-15k (CC BY-SA 3.0). Every row has a
human-written instruction AND a human-written answer, so one dataset gives us
both the prompts we send to every model and the "human" class.

Outputs
  data/prompts.jsonl  one row per prompt: prompt_id, category, instruction,
                      prompt (instruction + length guide), split, core
  data/human.jsonl    the human answers, in the same schema as model samples

Usage
  python src/build_prompts.py                    # download from Hugging Face
  python src/build_prompts.py --from-jsonl x.jsonl   # offline / testing
"""
import argparse
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from common import now_iso, read_jsonl, split_for, stable_hash, word_count, write_jsonl  # noqa: E402

# Open-ended categories only: no reference passage, so the model writes freely.
CATEGORIES = ["open_qa", "general_qa", "brainstorming", "creative_writing"]

# Same instruction for every model and every app. Caps length so wordiness
# alone can't identify a model, and keeps generation cheap.
LENGTH_GUIDE = "Keep your answer under 250 words."


def normalise(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_rows(from_jsonl):
    if from_jsonl:
        return read_jsonl(from_jsonl)
    # Download the single JSONL file directly. No `datasets` dependency:
    # it pins huggingface_hub<2, which conflicts with vLLM.
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="databricks/databricks-dolly-15k",
        filename="databricks-dolly-15k.jsonl",
        repo_type="dataset",
    )
    return read_jsonl(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="total prompts")
    ap.add_argument("--core", type=int, default=150, help="prompts marked for manual app collection")
    ap.add_argument("--min-human-words", type=int, default=40)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--from-jsonl", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = load_rows(args.from_jsonl)

    seen = set()
    by_cat = defaultdict(list)
    for r in rows:
        cat = r.get("category")
        instr = (r.get("instruction") or "").strip()
        ctx = (r.get("context") or "").strip()
        resp = (r.get("response") or "").strip()
        if cat not in CATEGORIES or ctx:
            continue
        if not (20 <= len(instr) <= 400):
            continue
        if word_count(resp) < args.min_human_words:
            continue
        key = normalise(instr)
        if key in seen:
            continue
        seen.add(key)
        by_cat[cat].append({"instruction": instr, "response": resp, "category": cat})

    # Stratified sample: as even as the categories allow.
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
    per_cat = args.n // len(CATEGORIES)
    picked, leftovers = [], []
    for cat in CATEGORIES:
        picked += by_cat[cat][:per_cat]
        leftovers += by_cat[cat][per_cat:]
    rng.shuffle(leftovers)
    picked += leftovers[: max(0, args.n - len(picked))]

    # Core subset for manual collection from chat apps. Balanced by category
    # AND over-weighted toward test (60/10/30), because with ~150 answers per
    # closed model we need a decent held-out set for the learning-curve
    # experiment (train on 10/25/50/100, evaluate on the same ~45 prompts).
    for r in picked:
        r["split"] = split_for("p_" + stable_hash(r["instruction"]))
    split_quota = {"train": round(args.core * 0.6), "val": round(args.core * 0.1)}
    split_quota["test"] = args.core - split_quota["train"] - split_quota["val"]
    cat_quota = -(-args.core // len(CATEGORIES))  # ceil
    core_ids, cat_counts, split_counts = set(), Counter(), Counter()
    order = picked[:]
    rng.shuffle(order)
    for respect_cat in (True, False):
        for r in order:
            if len(core_ids) >= args.core or id(r) in core_ids:
                continue
            if split_counts[r["split"]] >= split_quota[r["split"]]:
                continue
            if respect_cat and cat_counts[r["category"]] >= cat_quota:
                continue
            core_ids.add(id(r))
            cat_counts[r["category"]] += 1
            split_counts[r["split"]] += 1

    prompts, human = [], []
    for r in picked:
        pid = "p_" + stable_hash(r["instruction"])
        split = r["split"]
        prompts.append({
            "prompt_id": pid,
            "category": r["category"],
            "instruction": r["instruction"],
            "prompt": f"{r['instruction']}\n\n{LENGTH_GUIDE}",
            "split": split,
            "core": id(r) in core_ids,
        })
        human.append({
            "sample_id": f"{pid}__human",
            "prompt_id": pid,
            "split": split,
            "category": r["category"],
            "source": "human",
            "model_label": "human",
            "family": "human",
            "text": r["response"],
            "origin": "databricks-dolly-15k",
            "created_at": now_iso(),
        })

    prompts.sort(key=lambda p: p["prompt_id"])
    human.sort(key=lambda h: h["prompt_id"])
    write_jsonl(os.path.join(args.out_dir, "prompts.jsonl"), prompts)
    write_jsonl(os.path.join(args.out_dir, "human.jsonl"), human)

    print(f"prompts: {len(prompts)}  (core: {sum(p['core'] for p in prompts)})")
    print("by category:", dict(Counter(p["category"] for p in prompts)))
    print("by split:   ", dict(Counter(p["split"] for p in prompts)))
    print("core split: ", dict(Counter(p["split"] for p in prompts if p["core"])))
    if len(prompts) < args.n:
        print(f"WARNING: only {len(prompts)} prompts passed the filters (asked for {args.n}).")


if __name__ == "__main__":
    main()
