"""Per-sample probabilities of a saved fine-tuned detector, for every evaluation condition.

finetune_classifier.py only wrote test probabilities for the full text. To
ensemble with the baseline we need the same detector's probabilities on the
validation set too (to choose calibration and the ensemble weight on val only),
and on the first 25/50/100/150 words of val and test. This script loads the
saved model (results/finetune/model, not in git) and writes them, using the same
row selection as the training script. No training, no new randomness.

  python src/finetune_probs.py --model-dir path/to/model            # CPU is fine, ~20 min
  python src/finetune_probs.py --model-dir path/to/model --device cuda

Writes results/finetune/probs_by_condition.jsonl, one line per
(split, n_words, sample): {"split","n_words","sample_id","label","probs"}.
Also prints how closely the full-text test rows match the committed
test_probs.jsonl (fp16 on GPU vs fp32 on CPU differ in the 3rd decimal).
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import read_jsonl  # noqa: E402

MIN_CLASS = 100
LENGTHS = [25, 50, 100, 150]


def first_words(text, n):
    return " ".join(text.split()[:n])


@torch.no_grad()
def probs_for(model, tok, texts, device, batch_size, max_len=512):
    """Softmax probabilities, batching texts of similar length together."""
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    amp = device.type == "cuda"
    for s in range(0, len(texts), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(**enc).logits
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data", default="data/clean/dataset.jsonl")
    ap.add_argument("--out", default="results/finetune/probs_by_condition.jsonl")
    ap.add_argument("--check", default="results/finetune/test_probs.jsonl")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="rows per split (smoke test)")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    rows = [r for r in read_jsonl(args.data) if "web_search" not in r["flags"]]
    counts = Counter(r["label"] for r in rows)
    rows = [r for r in rows if counts[r["label"]] >= MIN_CLASS]
    assert sorted({r["label"] for r in rows}) == labels, "label set differs from the trained model"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    full_test = {}
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for split in ("val", "test"):
            part = [r for r in rows if r["split"] == split]
            if args.limit:
                part = part[:args.limit]
            for n in [None] + LENGTHS:
                rs = [r for r in part if n is None or r["n_words"] >= n]
                texts = [r["text"] if n is None else first_words(r["text"], n) for r in rs]
                P = probs_for(model, tok, texts, device, args.batch_size)
                for r, p in zip(rs, P):
                    f.write(json.dumps({"split": split, "n_words": n, "sample_id": r["sample_id"], "label": r["label"],
                                        "probs": {lab: round(float(x), 5) for lab, x in zip(labels, p)}}) + "\n")
                    if split == "test" and n is None:
                        full_test[r["sample_id"]] = p
                print(f"{split:4s} {'full' if n is None else n!s:>4} words: {len(rs)} texts "
                      f"({time.time() - t0:.0f}s)", flush=True)

    if os.path.exists(args.check) and full_test:
        ref = {r["sample_id"]: r["probs"] for r in read_jsonl(args.check)}
        diffs, agree = [], []
        for sid, p in full_test.items():
            if sid in ref:
                q = np.array([ref[sid][lab] for lab in labels])
                diffs.append(float(np.abs(p - q).max()))
                agree.append(int(p.argmax() == q.argmax()))
        if diffs:
            print(f"check vs {args.check}: {len(diffs)} rows, max |dp| {max(diffs):.4f}, "
                  f"argmax agrees {np.mean(agree):.4f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
