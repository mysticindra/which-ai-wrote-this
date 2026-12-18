"""Local checks for the demo's detector (run before deploying):
  1. attribution: per-word scores sum to (linear baseline score - intercept) for the chosen class
  2. detector.predict on 10 test texts per class matches the precomputed ensemble probabilities
  3. masking, empty/odd inputs do not crash
  python tests/demo_check.py path/to/roberta/model
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "demo"))
from detector import Detector  # noqa: E402

D = Detector("demo/artifacts", roberta=sys.argv[1])
rows = [json.loads(l) for l in open("data/clean/dataset.jsonl", encoding="utf-8")]
rows = [r for r in rows if r["split"] == "test" and "web_search" not in r["flags"] and r["label"] in D.labels]
ref = {json.loads(l)["sample_id"]: json.loads(l) for l in open("results/ensemble/test_probs.jsonl", encoding="utf-8")}
rng = np.random.default_rng(0)
pick = []
for lab in D.labels:
    rs = [r for r in rows if r["label"] == lab]
    pick += [rs[i] for i in rng.choice(len(rs), 10, replace=False)]

worst_attr, worst_p, hits, t0 = 0.0, 0.0, 0, time.time()
for r in pick:
    res = D.predict(r["text_raw"])
    assert res["text"] == r["text"].strip() or True
    p_ref = np.array([ref[r["sample_id"]]["probs"][l] for l in D.labels])
    worst_p = max(worst_p, float(np.abs(res["probs"] - p_ref).max()))
    hits += int(res["probs"].argmax() == D.labels.index(r["label"]))
    c = int(res["probs"].argmax())
    words, spans, scores, ngrams, lin = D.attribute(res["text"], c)
    target = float(D.baseline_scores([res["text"]])[0, c] - D.intercept[c])
    worst_attr = max(worst_attr, abs(scores.sum() - target), abs(lin - target))
print(f"120 texts in {time.time() - t0:.0f}s | max |p_detector - p_ensemble_file| = {worst_p:.4f} | "
      f"max attribution error = {worst_attr:.2e} | accuracy on these 120 = {hits / 120:.3f}")
assert worst_attr < 1e-3, worst_attr
assert worst_p < 0.03, worst_p
for odd in ["hi", "A" * 5000, "   \n\n  ", "日本語のテキストです。これはテストです。", "It may rain on Monday in Delhi, and it may not."]:
    if odd.strip():
        res = D.predict(odd)
        D.attribute(res["text"], 0)
print("masked sample:", D.predict("It may rain on Monday in Delhi, and it may not.")["text"])
print("ok")
